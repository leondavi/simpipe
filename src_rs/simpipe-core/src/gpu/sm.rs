//! Cycle-level streaming-multiprocessor model.
//!
//! Warps issue in order, so instructions are executed functionally at issue
//! time; timing is tracked with a per-warp register scoreboard, per-partition
//! execution pipelines, banked shared memory, coalesced global accesses
//! through the cache hierarchy, block barriers and the SIMT reconvergence
//! stack. Cycles in which no SM can make progress are skipped in one step
//! (with their stall statistics replicated), which keeps memory-bound
//! kernels fast to simulate.

use super::asm::Kernel;
use super::config::{GpuConfig, SchedPolicy};
use super::isa::*;
use super::stats::*;
use crate::mem::{AccessKind, GuestMemory, MemSystem};

/// Memory-coalescing segment size (bytes).
const COALESCE_BYTES: u64 = 128;
use crate::types::{SimError, SimResult};

#[derive(Clone, Copy, Debug)]
struct Entry {
    pc: u32,
    rpc: u32,
    mask: u64,
}

#[derive(Clone, Default)]
struct Warp {
    live: bool,
    block: usize,
    /// Warp index within its block.
    wib: u32,
    age: u64,
    stack: Vec<Entry>,
    regs: Vec<u32>,
    preds: [u64; 8],
    reg_ready: Vec<u64>,
    reg_mem: Vec<bool>,
    pred_ready: [u64; 8],
    /// Completion of the latest outstanding memory operation (for exit/membar).
    drain_ready: u64,
    next_issue: u64,
    at_barrier: bool,
    /// Lower bound on the next cycle this warp can issue (from its last check).
    wake: u64,
    wreason: Option<Reason>,
}

#[derive(Clone, Default)]
struct Block {
    live: bool,
    ctaid: [u32; 3],
    live_warps: u32,
    waiting: u32,
    shared: Vec<u8>,
    warps: Vec<usize>,
}

#[derive(Clone, Default)]
struct Sched {
    /// Resident warp slots, oldest first (two-level: active set first).
    warps: Vec<usize>,
    /// Last issued warp slot.
    last: Option<usize>,
    order: Vec<usize>,
}

#[derive(Clone, Default)]
struct TimelineAcc {
    warp_cycles: u64,
    cycles: u64,
    issued: u64,
    stalls: StallBreakdown,
    next_boundary: u64,
}

#[derive(Clone)]
struct Sm {
    id: u32,
    warps: Vec<Warp>,
    blocks: Vec<Block>,
    nblocks: u32,
    nwarps: u32,
    l1: usize,
    /// Busy-until cycle of each pipeline: [alu, sfu, ldst].
    units: [Vec<u64>; 3],
    sched: Vec<Sched>,
    active_cycles: u64,
    warp_cycles: u64,
    warp_insts: u64,
    tl: TimelineAcc,
    /// Nothing on this SM can change before this cycle (event skipping).
    wake: u64,
    /// Slot reasons computed at the last evaluated cycle (valid until `wake`).
    cached: StallBreakdown,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reason {
    Scoreboard,
    Memory,
    Pipeline,
    Barrier,
}

enum Check {
    Ready(Option<usize>),
    Stall(Reason, u64),
}

fn unit_kind(u: Unit) -> Option<usize> {
    match u {
        Unit::Alu => Some(0),
        Unit::Sfu => Some(1),
        Unit::Ldst => Some(2),
        Unit::Ctrl => None,
    }
}

/// Pre-decoded scheduling information for one instruction.
#[derive(Clone, Copy)]
struct Deps {
    regs: [u8; 4],
    nregs: u8,
    preds: [u8; 4],
    npreds: u8,
    /// Pipeline kind (index into `Sm::units`), or `NO_UNIT` for control.
    unit: u8,
    /// 0 = none, 1 = membar (outstanding memory), 2 = exit (all registers too).
    drain: u8,
}

const NO_UNIT: u8 = u8::MAX;

impl Deps {
    fn of(ins: &Instr) -> Deps {
        let mut d = Deps { regs: [0; 4], nregs: 0, preds: [0; 4], npreds: 0, unit: NO_UNIT, drain: 0 };
        for r in ins.src_regs().chain(ins.dst_reg()) {
            if !d.regs[..d.nregs as usize].contains(&r) {
                d.regs[d.nregs as usize] = r;
                d.nregs += 1;
            }
        }
        for p in ins.src_preds().chain(ins.dst_pred()) {
            if !d.preds[..d.npreds as usize].contains(&p) {
                d.preds[d.npreds as usize] = p;
                d.npreds += 1;
            }
        }
        d.unit = unit_kind(ins.unit()).map(|u| u as u8).unwrap_or(NO_UNIT);
        d.drain = match ins.op {
            Opcode::Membar => 1,
            Opcode::Exit => 2,
            _ => 0,
        };
        d
    }
}

/// Per-launch simulation state.
pub(crate) struct Engine<'a> {
    cfg: &'a GpuConfig,
    k: &'a Kernel,
    deps: Vec<Deps>,
    params: &'a [u32],
    grid: [u32; 3],
    block: [u32; 3],
    gmem: &'a mut GuestMemory,
    /// Live allocations (address, bytes), sorted by address.
    allocs: &'a [(u64, u64)],
    ms: MemSystem,
    l2: usize,
    /// Per-sector serialization point of global atomics at the L2.
    atom_free: crate::mem::guest::FastMap<u64, u64>,
    sms: Vec<Sm>,
    next_block: u32,
    total_blocks: u32,
    ws: usize,
    nregs: usize,
    threads_per_block: u32,
    warps_per_block: u32,
    blocks_per_sm: u32,
    age: u64,
    lane_sum: u64,
    stats: LaunchStats,
    lines: Vec<(u64, u64)>,
}

/// Occupancy calculation: (blocks per SM, limiter, regs per thread allocated).
pub(crate) fn occupancy(cfg: &GpuConfig, k: &Kernel, threads_per_block: u32) -> SimResult<(u32, &'static str, u32)> {
    let ws = cfg.warp_size;
    let wpb = threads_per_block.div_ceil(ws);
    let g = cfg.reg_alloc_granularity.max(1);
    let regs = k.regs_used.div_ceil(g) * g;
    if k.regs_used > cfg.max_regs_per_thread {
        return Err(SimError::Config(format!(
            "kernel uses {} registers per thread, the GPU allows {}",
            k.regs_used, cfg.max_regs_per_thread
        )));
    }
    let mut limits: Vec<(u32, &'static str)> = vec![
        (cfg.max_warps_per_sm / wpb.max(1), "warps"),
        (cfg.max_blocks_per_sm, "blocks"),
        (cfg.regs_per_sm / (regs * wpb * ws).max(1), "registers"),
    ];
    if let Some(n) = cfg.shared_mem_per_sm.checked_div(k.shared_bytes) {
        limits.push((n, "shared_memory"));
    }
    let (n, lim) = limits.iter().copied().min_by_key(|(n, _)| *n).unwrap();
    if n == 0 {
        return Err(SimError::Config(format!(
            "a block of {threads_per_block} threads does not fit on an SM (limited by {lim})"
        )));
    }
    Ok((n, lim, regs))
}

#[inline]
fn opv(w: &Warp, o: &Operand, lane: usize, ws: usize, sp: &Specials) -> u32 {
    match *o {
        Operand::Reg(r) => w.regs[r as usize * ws + lane],
        Operand::Imm(v) => v,
        Operand::Pred { idx, neg } => (((w.preds[idx as usize] >> lane) & 1 == 1) != neg) as u32,
        Operand::Sreg(s) => sp.get(s, lane),
        Operand::Mem { .. } | Operand::None => 0,
    }
}

#[inline]
fn lane_mask(ws: usize) -> u64 {
    if ws >= 64 {
        u64::MAX
    } else {
        (1u64 << ws) - 1
    }
}

/// Read operand `o` for all lanes in `mask` into `out`.
#[inline]
fn gather(w: &Warp, o: &Operand, mask: u64, ws: usize, sp: &Specials, out: &mut [u32; 64]) {
    match *o {
        Operand::None => {}
        Operand::Reg(r) => {
            let base = r as usize * ws;
            out[..ws].copy_from_slice(&w.regs[base..base + ws]);
        }
        Operand::Imm(v) => out[..ws].fill(v),
        _ => {
            let mut m = mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                out[lane] = opv(w, o, lane, ws, sp);
            }
        }
    }
}

struct Specials {
    wib: u32,
    ws: u32,
    block: [u32; 3],
    grid: [u32; 3],
    ctaid: [u32; 3],
    warp_slot: u32,
    sm: u32,
    clock: u32,
}

impl Specials {
    #[inline]
    fn get(&self, s: Sreg, lane: usize) -> u32 {
        let lin = self.wib * self.ws + lane as u32;
        match s {
            Sreg::Tid(0) => lin % self.block[0],
            Sreg::Tid(1) => (lin / self.block[0]) % self.block[1],
            Sreg::Tid(_) => lin / (self.block[0] * self.block[1]),
            Sreg::Ntid(d) => self.block[d as usize],
            Sreg::Ctaid(d) => self.ctaid[d as usize],
            Sreg::Nctaid(d) => self.grid[d as usize],
            Sreg::LaneId => lane as u32,
            Sreg::WarpId => self.warp_slot,
            Sreg::SmId => self.sm,
            Sreg::Clock => self.clock,
            Sreg::WarpSize => self.ws,
        }
    }
}

#[inline]
fn f(v: u32) -> f32 {
    f32::from_bits(v)
}
#[inline]
fn b(v: f32) -> u32 {
    v.to_bits()
}

fn alu(op: Opcode, ty: Ty, a: u32, bb: u32, c: u32) -> u32 {
    use Opcode::*;
    let fl = ty.is_float();
    let sg = ty.is_signed();
    match op {
        Mov => a,
        Add if fl => b(f(a) + f(bb)),
        Add => a.wrapping_add(bb),
        Sub if fl => b(f(a) - f(bb)),
        Sub => a.wrapping_sub(bb),
        Mul if fl => b(f(a) * f(bb)),
        Mul => a.wrapping_mul(bb),
        MulHi if sg => ((a as i32 as i64 * bb as i32 as i64) >> 32) as u32,
        MulHi => ((a as u64 * bb as u64) >> 32) as u32,
        // PTX mad.rn.f32 (sm_20 and later) is a fused multiply-add.
        Mad if fl => b(f(a).mul_add(f(bb), f(c))),
        Mad => a.wrapping_mul(bb).wrapping_add(c),
        Fma => b(f(a).mul_add(f(bb), f(c))),
        Div if fl => b(f(a) / f(bb)),
        Div if sg => {
            let (x, y) = (a as i32, bb as i32);
            if y == 0 {
                u32::MAX
            } else {
                x.wrapping_div(y) as u32
            }
        }
        Div => a.checked_div(bb).unwrap_or(u32::MAX),
        Rem if sg => {
            let (x, y) = (a as i32, bb as i32);
            if y == 0 {
                a
            } else {
                x.wrapping_rem(y) as u32
            }
        }
        Rem => a.checked_rem(bb).unwrap_or(a),
        Neg if fl => b(-f(a)),
        Neg => a.wrapping_neg(),
        Abs if fl => b(f(a).abs()),
        Abs if sg => (a as i32).wrapping_abs() as u32,
        Abs => a,
        Min if fl => b(f(a).min(f(bb))),
        Min if sg => (a as i32).min(bb as i32) as u32,
        Min => a.min(bb),
        Max if fl => b(f(a).max(f(bb))),
        Max if sg => (a as i32).max(bb as i32) as u32,
        Max => a.max(bb),
        And => a & bb,
        Or => a | bb,
        Xor => a ^ bb,
        Not => !a,
        Shl => {
            if bb >= 32 {
                0
            } else {
                a << bb
            }
        }
        Shr if sg => ((a as i32) >> bb.min(31)) as u32,
        Shr => {
            if bb >= 32 {
                0
            } else {
                a >> bb
            }
        }
        Rcp => b(1.0 / f(a)),
        Sqrt => b(f(a).sqrt()),
        Rsqrt => b(1.0 / f(a).sqrt()),
        Sin => b(f(a).sin()),
        Cos => b(f(a).cos()),
        Ex2 => b(f(a).exp2()),
        Lg2 => b(f(a).log2()),
        _ => 0,
    }
}

fn cmp(c: Cmp, ty: Ty, a: u32, bb: u32) -> bool {
    use std::cmp::Ordering;
    let ord = if ty.is_float() {
        match f(a).partial_cmp(&f(bb)) {
            Some(o) => o,
            // Unordered (NaN): only `ne` is true, as for C's `!=`. PTX's
            // ordered `setp.ne` would be false; it spells this one `neu`.
            None => return c == Cmp::Ne,
        }
    } else if ty.is_signed() {
        (a as i32).cmp(&(bb as i32))
    } else {
        a.cmp(&bb)
    };
    match c {
        Cmp::Eq => ord == Ordering::Equal,
        Cmp::Ne => ord != Ordering::Equal,
        Cmp::Lt => ord == Ordering::Less,
        Cmp::Le => ord != Ordering::Greater,
        Cmp::Gt => ord == Ordering::Greater,
        Cmp::Ge => ord != Ordering::Less,
    }
}

/// Narrow/extend a 32-bit value to `ty`.
fn fit(v: i64, ty: Ty) -> u32 {
    match ty {
        Ty::U8 => v as u8 as u32,
        Ty::S8 => v as i8 as i32 as u32,
        Ty::U16 => v as u16 as u32,
        Ty::S16 => v as i16 as i32 as u32,
        _ => v as u32,
    }
}

fn cvt(a: u32, to: Ty, from: Ty, rnd: Rnd) -> u32 {
    if from.is_float() {
        let x = f(a);
        let r = match rnd {
            Rnd::None | Rnd::Zero => x.trunc(),
            Rnd::Nearest => x.round_ties_even(),
            Rnd::Down => x.floor(),
            Rnd::Up => x.ceil(),
        };
        return match to {
            Ty::F32 if rnd == Rnd::None => a,
            Ty::F32 => b(r),
            Ty::S32 | Ty::B32 => r as i32 as u32,
            Ty::U32 => r as u32,
            Ty::U8 => r as u8 as u32,
            Ty::S8 => r as i8 as i32 as u32,
            Ty::U16 => r as u16 as u32,
            Ty::S16 => r as i16 as i32 as u32,
        };
    }
    let v: i64 = match from {
        Ty::S32 => a as i32 as i64,
        Ty::S8 => a as i8 as i64,
        Ty::S16 => a as i16 as i64,
        Ty::U8 => (a & 0xff) as i64,
        Ty::U16 => (a & 0xffff) as i64,
        _ => a as i64,
    };
    match to {
        Ty::F32 => b(v as f32),
        t => fit(v, t),
    }
}

fn atom_apply(op: AtomOp, ty: Ty, old: u32, bv: u32, cv: u32) -> u32 {
    match op {
        AtomOp::Add if ty.is_float() => b(f(old) + f(bv)),
        AtomOp::Add => old.wrapping_add(bv),
        AtomOp::Min if ty.is_signed() => (old as i32).min(bv as i32) as u32,
        AtomOp::Min => old.min(bv),
        AtomOp::Max if ty.is_signed() => (old as i32).max(bv as i32) as u32,
        AtomOp::Max => old.max(bv),
        AtomOp::Exch => bv,
        AtomOp::Cas => {
            if old == bv {
                cv
            } else {
                old
            }
        }
        AtomOp::And => old & bv,
        AtomOp::Or => old | bv,
        AtomOp::Xor => old ^ bv,
    }
}

#[inline]
fn advance(stack: &mut Vec<Entry>) {
    if let Some(top) = stack.last_mut() {
        top.pc += 1;
    }
    while let Some(top) = stack.last() {
        if top.pc == top.rpc {
            stack.pop();
        } else {
            break;
        }
    }
}

/// Outcome of executing one warp instruction.
struct Exec {
    /// Cycles the execution pipeline is occupied.
    busy: u64,
    /// Pipeline kind used (index into `Sm::units`), None for control.
    kind: Option<usize>,
    done: bool,
    barrier: bool,
}

impl<'a> Engine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cfg: &'a GpuConfig,
        k: &'a Kernel,
        params: &'a [u32],
        grid: [u32; 3],
        block: [u32; 3],
        gmem: &'a mut GuestMemory,
        allocs: &'a [(u64, u64)],
    ) -> SimResult<Self> {
        cfg.validate()?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(SimError::Config("grid and block dimensions must be >= 1".into()));
        }
        if (params.len() as u32) < k.params_used {
            return Err(SimError::Config(format!(
                "kernel `{}` reads {} parameter(s) but {} were passed",
                k.name,
                k.params_used,
                params.len()
            )));
        }
        let tpb64 = block[0] as u64 * block[1] as u64 * block[2] as u64;
        let total64 = grid[0] as u64 * grid[1] as u64 * grid[2] as u64;
        if tpb64 > 4096 || total64 > u32::MAX as u64 {
            return Err(SimError::Config("block too large (max 4096 threads) or grid too large".into()));
        }
        let tpb = tpb64 as u32;
        let (bps, limiter, regs_alloc) = occupancy(cfg, k, tpb)?;
        let ws = cfg.warp_size as usize;
        let wpb = tpb.div_ceil(cfg.warp_size);

        let mut ms = MemSystem::new(cfg.dram.clone());
        let l2 = ms.add_cache(cfg.l2.clone(), None);
        let nsched = cfg.schedulers_per_sm as usize;
        let sms = (0..cfg.num_sms)
            .map(|id| {
                let mut l1cfg = cfg.l1.clone();
                l1cfg.name = format!("l1d.sm{id}");
                let l1 = ms.add_cache(l1cfg, Some(l2));
                Sm {
                    id,
                    warps: vec![Warp::default(); cfg.max_warps_per_sm as usize],
                    blocks: vec![Block::default(); bps as usize],
                    nblocks: 0,
                    nwarps: 0,
                    l1,
                    units: [
                        vec![0; cfg.alu.units as usize],
                        vec![0; cfg.sfu.units as usize],
                        vec![0; cfg.ldst.units as usize],
                    ],
                    sched: vec![Sched::default(); nsched],
                    active_cycles: 0,
                    warp_cycles: 0,
                    warp_insts: 0,
                    tl: TimelineAcc { next_boundary: cfg.timeline_interval, ..Default::default() },
                    wake: 0,
                    cached: StallBreakdown::default(),
                }
            })
            .collect();
        let stats = LaunchStats {
            kernel: k.name.clone(),
            grid,
            block,
            blocks_per_sm: bps,
            warps_per_block: wpb,
            regs_per_thread: regs_alloc,
            occupancy_limiter: limiter.to_string(),
            theoretical_occupancy: (bps * wpb) as f64 / cfg.max_warps_per_sm as f64,
            ..Default::default()
        };
        Ok(Engine {
            cfg,
            k,
            deps: k.instrs.iter().map(Deps::of).collect(),
            params,
            grid,
            block,
            gmem,
            allocs,
            ms,
            atom_free: Default::default(),
            l2,
            sms,
            next_block: 0,
            total_blocks: total64 as u32,
            ws,
            nregs: k.regs_used.max(1) as usize,
            threads_per_block: tpb,
            warps_per_block: wpb,
            blocks_per_sm: bps,
            age: 0,
            lane_sum: 0,
            stats,
            lines: Vec::with_capacity(64),
        })
    }

    /// Dispatch pending blocks round-robin over the SMs, one block per SM per
    /// round and at most `cta_dispatch_per_cycle` rounds (0 = until full).
    fn dispatch(&mut self, t: u64) -> bool {
        let rounds = match self.cfg.cta_dispatch_per_cycle {
            0 => u32::MAX,
            n => n,
        };
        let mut any = false;
        for _ in 0..rounds {
            let mut this_round = false;
            for smi in 0..self.sms.len() {
                if self.next_block < self.total_blocks && self.sms[smi].nblocks < self.blocks_per_sm {
                    self.dispatch_one(smi, t);
                    this_round = true;
                }
            }
            any |= this_round;
            if !this_round {
                break;
            }
        }
        any
    }

    fn dispatch_one(&mut self, smi: usize, t: u64) {
        let id = self.next_block;
        self.next_block += 1;
        let (gx, gy) = (self.grid[0], self.grid[1]);
        let ctaid = [id % gx, (id / gx) % gy, id / (gx * gy)];
        let ws = self.ws;
        let nregs = self.nregs;
        let tpb = self.threads_per_block;
        let wpb = self.warps_per_block;
        let shared = self.k.shared_bytes as usize;
        let start = t + self.cfg.block_launch_latency as u64;
        let nsched = self.cfg.schedulers_per_sm as usize;
        let sm = &mut self.sms[smi];
        let bslot = sm.blocks.iter().position(|b| !b.live).expect("block slot");
        let mut warps = Vec::with_capacity(wpb as usize);
        let mut search = 0;
        for wib in 0..wpb {
            while sm.warps[search].live {
                search += 1;
            }
            let slot = search;
            search += 1;
            let mut mask = 0u64;
            for lane in 0..ws as u32 {
                if wib * ws as u32 + lane < tpb {
                    mask |= 1 << lane;
                }
            }
            self.age += 1;
            let w = &mut sm.warps[slot];
            w.live = true;
            w.block = bslot;
            w.wib = wib;
            w.age = self.age;
            w.stack.clear();
            w.stack.push(Entry { pc: 0, rpc: NO_PC, mask });
            w.regs.clear();
            w.regs.resize(nregs * ws, 0);
            w.preds = [0; 8];
            w.reg_ready.clear();
            w.reg_ready.resize(nregs, 0);
            w.reg_mem.clear();
            w.reg_mem.resize(nregs, false);
            w.pred_ready = [0; 8];
            w.drain_ready = 0;
            w.next_issue = start;
            w.at_barrier = false;
            w.wake = 0;
            w.wreason = None;
            sm.sched[slot % nsched].warps.push(slot);
            warps.push(slot);
        }
        let blk = &mut sm.blocks[bslot];
        blk.live = true;
        blk.ctaid = ctaid;
        blk.live_warps = wpb;
        blk.waiting = 0;
        blk.shared.clear();
        blk.shared.resize(shared, 0);
        blk.warps = warps;
        sm.nblocks += 1;
        sm.nwarps += wpb;
        sm.wake = sm.wake.min(t);
    }

    fn check(cfg: &GpuConfig, deps: &[Deps], w: &Warp, units: &[Vec<u64>; 3], s: usize, t: u64) -> Check {
        if w.at_barrier {
            return Check::Stall(Reason::Barrier, u64::MAX);
        }
        if w.next_issue > t {
            return Check::Stall(Reason::Pipeline, w.next_issue);
        }
        let top = w.stack.last().expect("live warp has a stack");
        let d = &deps[top.pc as usize];
        let mut ready = 0u64;
        let mut mem = false;
        for &r in &d.regs[..d.nregs as usize] {
            let rr = w.reg_ready[r as usize];
            ready = ready.max(rr);
            mem |= rr > t && w.reg_mem[r as usize];
        }
        for &p in &d.preds[..d.npreds as usize] {
            ready = ready.max(w.pred_ready[p as usize]);
        }
        if d.drain > 0 {
            ready = ready.max(w.drain_ready);
            mem |= w.drain_ready > t;
            if d.drain == 2 {
                for (r, &rr) in w.reg_ready.iter().enumerate() {
                    ready = ready.max(rr);
                    mem |= rr > t && w.reg_mem[r];
                }
            }
        }
        if ready > t {
            return Check::Stall(if mem { Reason::Memory } else { Reason::Scoreboard }, ready);
        }
        if d.unit == NO_UNIT {
            return Check::Ready(None);
        }
        let us = &units[d.unit as usize];
        let nsched = cfg.schedulers_per_sm as usize;
        let mut earliest = u64::MAX;
        for (u, &busy) in us.iter().enumerate() {
            if us.len() >= nsched && u % nsched != s {
                continue;
            }
            if busy <= t {
                return Check::Ready(Some(u));
            }
            earliest = earliest.min(busy);
        }
        Check::Stall(Reason::Pipeline, earliest)
    }

    /// Simulate one cycle of SM `smi`. Returns (issued, next event, slot reasons).
    fn sm_cycle(&mut self, smi: usize, t: u64) -> SimResult<(u32, u64, StallBreakdown)> {
        let nsched = self.cfg.schedulers_per_sm as usize;
        let width = self.cfg.issue_width;
        {
            // Event skipping: if no warp on this SM can become eligible before
            // `wake`, this cycle looks exactly like the last evaluated one.
            let sm = &self.sms[smi];
            if t < sm.wake && sm.nwarps > 0 {
                return Ok((0, sm.wake, sm.cached));
            }
        }
        let mut reasons = StallBreakdown::default();
        if self.sms[smi].nwarps == 0 {
            let slots = (nsched as u64) * width as u64;
            if self.next_block >= self.total_blocks {
                reasons.drained = slots;
            } else {
                reasons.idle = slots;
            }
            return Ok((0, u64::MAX, reasons));
        }
        let mut issued_total = 0;
        let mut next_event = u64::MAX;
        for s in 0..nsched {
            let mut order = std::mem::take(&mut self.sms[smi].sched[s].order);
            order.clear();
            {
                let sc = &self.sms[smi].sched[s];
                let n = sc.warps.len();
                match self.cfg.scheduler {
                    SchedPolicy::Gto => {
                        let warps = &self.sms[smi].warps;
                        if let Some(l) = sc.last.filter(|&l| warps[l].live && l % nsched == s) {
                            order.push(l);
                        }
                        order.extend(sc.warps.iter().copied().filter(|&w| Some(w) != sc.last));
                    }
                    SchedPolicy::Lrr => {
                        let start =
                            sc.last.and_then(|l| sc.warps.iter().position(|&w| w == l)).map(|p| p + 1).unwrap_or(0);
                        for i in 0..n {
                            order.push(sc.warps[(start + i) % n]);
                        }
                    }
                    SchedPolicy::TwoLevel => {
                        // The active set is the first `two_level_active` *live*
                        // warps; exited warps never occupy active slots.
                        let warps = &self.sms[smi].warps;
                        let lim = self.cfg.two_level_active.max(1) as usize;
                        let active: Vec<usize> =
                            sc.warps.iter().copied().filter(|&w| warps[w].live).take(lim).collect();
                        let m = active.len();
                        let start =
                            sc.last.and_then(|l| active.iter().position(|&w| w == l)).map(|p| p + 1).unwrap_or(0);
                        for i in 0..m {
                            order.push(active[(start + i) % m]);
                        }
                    }
                }
            }
            let mut issued = 0u32;
            let mut first_reason: Option<Reason> = None;
            let mut demote: Vec<usize> = Vec::new();
            for &wi in &order {
                if issued >= width {
                    next_event = next_event.min(t + 1);
                    break;
                }
                let sm = &self.sms[smi];
                let w = &sm.warps[wi];
                if !w.live {
                    continue;
                }
                if w.wake > t {
                    // Cached: nothing this warp depends on can change before `wake`.
                    if let Some(r) = w.wreason {
                        first_reason.get_or_insert(r);
                    }
                    next_event = next_event.min(w.wake);
                    continue;
                }
                match Self::check(self.cfg, &self.deps, w, &sm.units, s, t) {
                    Check::Ready(unit) => {
                        self.issue(smi, wi, unit, t)?;
                        issued += 1;
                        self.sms[smi].sched[s].last = Some(wi);
                    }
                    Check::Stall(r, e) => {
                        first_reason.get_or_insert(r);
                        next_event = next_event.min(e);
                        let w = &mut self.sms[smi].warps[wi];
                        w.wake = e;
                        w.wreason = Some(r);
                        // Two-level: warps waiting on long-latency events (memory,
                        // barriers) leave the active set so pending warps can run.
                        if matches!(r, Reason::Memory | Reason::Barrier) && self.cfg.scheduler == SchedPolicy::TwoLevel
                        {
                            demote.push(wi);
                        }
                    }
                }
            }
            if !demote.is_empty() {
                let sc = &mut self.sms[smi].sched[s];
                if sc.warps.len() > self.cfg.two_level_active as usize {
                    for d in demote {
                        if let Some(p) = sc.warps.iter().position(|&w| w == d) {
                            sc.warps.remove(p);
                            sc.warps.push(d);
                        }
                    }
                    // Pending warps just entered the active set: they were not
                    // part of `next_event`, so look at them next cycle.
                    next_event = next_event.min(t + 1);
                }
            }
            self.sms[smi].sched[s].order = order;
            reasons.issued += issued as u64;
            let rest = (width - issued) as u64;
            if rest > 0 {
                match first_reason {
                    Some(Reason::Scoreboard) => reasons.scoreboard += rest,
                    Some(Reason::Memory) => reasons.memory += rest,
                    Some(Reason::Pipeline) => reasons.pipeline += rest,
                    Some(Reason::Barrier) => reasons.barrier += rest,
                    None => reasons.idle += rest,
                }
            }
            issued_total += issued;
        }
        if issued_total > 0 {
            next_event = next_event.min(t + 1);
        }
        let sm = &mut self.sms[smi];
        sm.wake = next_event;
        sm.cached = reasons;
        Ok((issued_total, next_event, reasons))
    }

    fn issue(&mut self, smi: usize, wi: usize, unit: Option<usize>, t: u64) -> SimResult<()> {
        let ex = self.exec(smi, wi, t)?;
        let ws = self.ws as u64;
        let cfg = self.cfg;
        let sm = &mut self.sms[smi];
        sm.warp_insts += 1;
        if let (Some(u), Some(kind)) = (unit, ex.kind) {
            let lanes = match kind {
                0 => cfg.alu.lanes,
                1 => cfg.sfu.lanes,
                _ => cfg.ldst.lanes,
            } as u64;
            let occ = ws.div_ceil(lanes).max(ex.busy).max(1);
            sm.units[kind][u] = t + occ;
        }
        let w = &mut sm.warps[wi];
        w.next_issue = w.next_issue.max(t + 1);
        w.wake = t + 1;
        w.wreason = None;
        if ex.barrier {
            let bslot = w.block;
            w.at_barrier = true;
            let blk = &mut sm.blocks[bslot];
            blk.waiting += 1;
            if blk.waiting == blk.live_warps {
                self.release_barrier(smi, bslot, t);
            }
        }
        if ex.done {
            self.retire_warp(smi, wi, t);
        }
        Ok(())
    }

    fn release_barrier(&mut self, smi: usize, bslot: usize, t: u64) {
        let sm = &mut self.sms[smi];
        let warps = std::mem::take(&mut sm.blocks[bslot].warps);
        for &w in &warps {
            let wp = &mut sm.warps[w];
            if wp.live && wp.at_barrier {
                wp.at_barrier = false;
                wp.next_issue = wp.next_issue.max(t + 1);
                wp.wake = 0;
            }
        }
        sm.blocks[bslot].warps = warps;
        sm.blocks[bslot].waiting = 0;
        self.stats.barriers += 1;
    }

    fn retire_warp(&mut self, smi: usize, wi: usize, t: u64) {
        let nsched = self.cfg.schedulers_per_sm as usize;
        let sm = &mut self.sms[smi];
        sm.warps[wi].live = false;
        sm.nwarps -= 1;
        let sc = &mut sm.sched[wi % nsched];
        if let Some(p) = sc.warps.iter().position(|&w| w == wi) {
            sc.warps.remove(p);
        }
        let bslot = sm.warps[wi].block;
        let blk = &mut sm.blocks[bslot];
        blk.live_warps -= 1;
        if blk.live_warps == 0 {
            blk.live = false;
            sm.nblocks -= 1;
        } else if blk.waiting > 0 && blk.waiting == blk.live_warps {
            self.release_barrier(smi, bslot, t);
        }
    }

    /// Execute the next instruction of warp `wi` functionally and compute
    /// its timing effects.
    fn exec(&mut self, smi: usize, wi: usize, t: u64) -> SimResult<Exec> {
        let cfg = self.cfg;
        let k = self.k;
        let ws = self.ws;
        let sm = &mut self.sms[smi];
        let sm_id = sm.id;
        let l1 = sm.l1;
        let bslot = sm.warps[wi].block;
        let ctaid = sm.blocks[bslot].ctaid;
        let (warps, blocks) = (&mut sm.warps, &mut sm.blocks);
        let w = &mut warps[wi];
        let shared = &mut blocks[bslot].shared;
        let top = *w.stack.last().unwrap();
        let pc = top.pc as usize;
        let ins = &k.instrs[pc];
        let mask = top.mask;
        let gmask = match ins.guard {
            Some((p, neg)) => mask & if neg { !w.preds[p as usize] } else { w.preds[p as usize] },
            None => mask,
        };
        let st = &mut self.stats;
        st.warp_insts += 1;
        st.thread_insts += gmask.count_ones() as u64;
        self.lane_sum += mask.count_ones() as u64;
        let sp = Specials {
            wib: w.wib,
            ws: ws as u32,
            block: self.block,
            grid: self.grid,
            ctaid,
            warp_slot: wi as u32,
            sm: sm_id,
            clock: t as u32,
        };
        let unit = ins.unit();
        match unit {
            Unit::Alu => st.unit_mix.alu += 1,
            Unit::Sfu => st.unit_mix.sfu += 1,
            Unit::Ldst => st.unit_mix.ldst += 1,
            Unit::Ctrl => st.unit_mix.ctrl += 1,
        }
        let mut lat: u64 = match unit {
            Unit::Alu => cfg.alu.latency as u64,
            Unit::Sfu => cfg.sfu.latency as u64,
            Unit::Ldst => cfg.ldst.latency as u64,
            Unit::Ctrl => 1,
        };
        let mut busy = 0u64;
        let mut res = Exec { busy: 0, kind: unit_kind(unit), done: false, barrier: false };
        let thread_err = |lane: usize, msg: String| -> SimError {
            let lin = sp.wib * ws as u32 + lane as u32;
            SimError::Other(format!(
                "kernel `{}` line {} (pc {pc}): {msg} [block ({},{},{}) thread {lin}]",
                k.name, ins.line, ctaid[0], ctaid[1], ctaid[2]
            ))
        };
        use Opcode as O;
        match ins.op {
            O::Mov
            | O::Add
            | O::Sub
            | O::Mul
            | O::MulHi
            | O::Mad
            | O::Fma
            | O::Div
            | O::Rem
            | O::Neg
            | O::Abs
            | O::Min
            | O::Max
            | O::And
            | O::Or
            | O::Xor
            | O::Not
            | O::Shl
            | O::Shr
            | O::Rcp
            | O::Sqrt
            | O::Rsqrt
            | O::Sin
            | O::Cos
            | O::Ex2
            | O::Lg2
            | O::Cvt
            | O::Selp => {
                if matches!(ins.op, O::Div | O::Rem) && !ins.ty.is_float() {
                    lat = cfg.int_div_latency as u64;
                }
                let d = ins.dst_reg().unwrap() as usize;
                let mut va = [0u32; 64];
                let mut vb = [0u32; 64];
                let mut vc = [0u32; 64];
                gather(w, &ins.srcs[0], gmask, ws, &sp, &mut va);
                gather(w, &ins.srcs[1], gmask, ws, &sp, &mut vb);
                gather(w, &ins.srcs[2], gmask, ws, &sp, &mut vc);
                let dst = &mut w.regs[d * ws..d * ws + ws];
                let full = gmask == lane_mask(ws);
                let (op, ty) = (ins.op, ins.ty);
                let (va, vb, vc) = (&va, &vb, &vc);
                let mut apply = |fun: &dyn Fn(u32, u32, u32) -> u32| {
                    if full {
                        for lane in 0..ws {
                            dst[lane] = fun(va[lane], vb[lane], vc[lane]);
                        }
                    } else {
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst[lane] = fun(va[lane], vb[lane], vc[lane]);
                        }
                    }
                };
                match op {
                    O::Cvt => apply(&|a, _, _| cvt(a, ty, ins.src_ty, ins.rnd)),
                    O::Selp => apply(&|a, bv, c| if c != 0 { a } else { bv }),
                    O::Mov => apply(&|a, _, _| a),
                    O::Add if !ty.is_float() => apply(&|a, bv, _| a.wrapping_add(bv)),
                    O::Add => apply(&|a, bv, _| b(f(a) + f(bv))),
                    O::Fma => apply(&|a, bv, c| b(f(a).mul_add(f(bv), f(c)))),
                    O::Shl => apply(&|a, bv, _| if bv >= 32 { 0 } else { a << bv }),
                    _ => apply(&|a, bv, c| alu(op, ty, a, bv, c)),
                }
                w.reg_ready[d] = t + lat;
                w.reg_mem[d] = false;
            }
            O::Setp(c) => {
                let d = ins.dst_pred().unwrap() as usize;
                let mut va = [0u32; 64];
                let mut vb = [0u32; 64];
                gather(w, &ins.srcs[0], gmask, ws, &sp, &mut va);
                gather(w, &ins.srcs[1], gmask, ws, &sp, &mut vb);
                let mut bits = 0u64;
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if cmp(c, ins.ty, va[lane], vb[lane]) {
                        bits |= 1 << lane;
                    }
                }
                w.preds[d] = (w.preds[d] & !gmask) | bits;
                w.pred_ready[d] = t + lat;
            }
            O::Vote(mode) => {
                lat = cfg.shfl_latency as u64;
                let (pi, neg) = match ins.srcs[0] {
                    Operand::Pred { idx, neg } => (idx as usize, neg),
                    _ => unreachable!(),
                };
                let pv = if neg { !w.preds[pi] } else { w.preds[pi] } & gmask;
                match mode {
                    VoteMode::Ballot => {
                        let d = ins.dst_reg().unwrap() as usize;
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            w.regs[d * ws + lane] = pv as u32;
                        }
                        w.reg_ready[d] = t + lat;
                        w.reg_mem[d] = false;
                    }
                    VoteMode::Any | VoteMode::All => {
                        let d = ins.dst_pred().unwrap() as usize;
                        let r = if mode == VoteMode::Any { pv != 0 } else { pv == gmask };
                        w.preds[d] = (w.preds[d] & !gmask) | if r { gmask } else { 0 };
                        w.pred_ready[d] = t + lat;
                    }
                }
            }
            O::Shfl(mode) => {
                lat = cfg.shfl_latency as u64;
                let d = ins.dst_reg().unwrap() as usize;
                let src = ins.srcs[0].reg().unwrap() as usize;
                let mut col = [0u32; 64];
                col[..ws].copy_from_slice(&w.regs[src * ws..src * ws + ws]);
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let bv = opv(w, &ins.srcs[1], lane, ws, &sp) as i64;
                    let l = lane as i64;
                    let sl = match mode {
                        ShflMode::Idx => bv.rem_euclid(ws as i64),
                        ShflMode::Up => l - bv,
                        ShflMode::Down => l + bv,
                        ShflMode::Xor => l ^ bv,
                    };
                    let v = if sl >= 0 && (sl as usize) < ws && (gmask >> sl) & 1 == 1 {
                        col[sl as usize]
                    } else {
                        col[lane]
                    };
                    w.regs[d * ws + lane] = v;
                }
                w.reg_ready[d] = t + lat;
                w.reg_mem[d] = false;
            }
            O::Ld(Space::Param) => {
                let d = ins.dst_reg().unwrap() as usize;
                let idx = match ins.srcs[0] {
                    Operand::Mem { off, .. } => off as usize,
                    _ => 0,
                };
                let v = self.params[idx];
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    w.regs[d * ws + lane] = v;
                }
                w.reg_ready[d] = t + lat;
                w.reg_mem[d] = false;
            }
            O::Ld(space) | O::St(space) | O::Atom(space, _) => {
                let size = ins.ty.bytes() as u64;
                let (base, off) = match ins.srcs[0] {
                    Operand::Mem { base, off } => (base, off),
                    _ => unreachable!(),
                };
                // Addresses are read once, before the functional effect: a load
                // or atomic may overwrite its own address register (`ld r2, [r2]`).
                let mut lane_addr = [0u64; 64];
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let bv = base.map(|r| w.regs[r as usize * ws + lane]).unwrap_or(0);
                    lane_addr[lane] = bv.wrapping_add(off as u32) as u64;
                }
                let is_store = matches!(ins.op, O::St(_));
                let is_atom = matches!(ins.op, O::Atom(..));
                let nact = gmask.count_ones() as u64;
                // Validate addresses first.
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let a = lane_addr[lane];
                    if a % size != 0 {
                        return Err(thread_err(lane, format!("misaligned {}-byte access at 0x{a:x}", size)));
                    }
                    let ok = match space {
                        Space::Global => in_alloc(self.allocs, a, size),
                        _ => a + size <= shared.len() as u64,
                    };
                    if !ok {
                        let sp_name = if space == Space::Global { "global" } else { "shared" };
                        return Err(thread_err(lane, format!("out-of-bounds {sp_name} access at 0x{a:x}")));
                    }
                }
                // Functional effect, lane order.
                let d = ins.dst_reg();
                let mut maxsame = 1u64;
                if is_atom {
                    st.atomic_insts += 1;
                    let aop = match ins.op {
                        O::Atom(_, a) => a,
                        _ => unreachable!(),
                    };
                    let mut addrs: Vec<u64> = Vec::with_capacity(nact as usize);
                    let mut m = gmask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let a = lane_addr[lane];
                        addrs.push(a);
                        let bv = opv(w, &ins.srcs[1], lane, ws, &sp);
                        let cv = opv(w, &ins.srcs[2], lane, ws, &sp);
                        let old = match space {
                            Space::Global => self.gmem.read_u32(a),
                            _ => u32::from_le_bytes(shared[a as usize..a as usize + 4].try_into().unwrap()),
                        };
                        let new = atom_apply(aop, ins.ty, old, bv, cv);
                        match space {
                            Space::Global => self.gmem.write_u32(a, new),
                            _ => shared[a as usize..a as usize + 4].copy_from_slice(&new.to_le_bytes()),
                        }
                        if let Some(d) = d {
                            w.regs[d as usize * ws + lane] = old;
                        }
                    }
                    addrs.sort_unstable();
                    let mut run = 1u64;
                    for i in 1..addrs.len() {
                        if addrs[i] == addrs[i - 1] {
                            run += 1;
                            maxsame = maxsame.max(run);
                        } else {
                            run = 1;
                        }
                    }
                } else {
                    let mut m = gmask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let a = lane_addr[lane];
                        if is_store {
                            let v = opv(w, &ins.srcs[1], lane, ws, &sp);
                            match space {
                                Space::Global => self.gmem.write_sized(a, size as u8, v as u64),
                                _ => {
                                    let bytes = v.to_le_bytes();
                                    shared[a as usize..(a + size) as usize].copy_from_slice(&bytes[..size as usize]);
                                }
                            }
                        } else {
                            let raw = match space {
                                Space::Global => self.gmem.read_sized(a, size as u8) as u32,
                                _ => {
                                    let mut bytes = [0u8; 4];
                                    bytes[..size as usize].copy_from_slice(&shared[a as usize..(a + size) as usize]);
                                    u32::from_le_bytes(bytes)
                                }
                            };
                            w.regs[d.unwrap() as usize * ws + lane] = fit(
                                match ins.ty {
                                    Ty::S8 => raw as u8 as i8 as i64,
                                    Ty::S16 => raw as u16 as i16 as i64,
                                    _ => raw as i64,
                                },
                                ins.ty,
                            );
                        }
                    }
                }
                // Timing.
                let done_at: u64;
                if nact == 0 {
                    done_at = t + 1;
                } else if space == Space::Global {
                    // Coalescing groups lanes by 128-byte segment; caches and
                    // DRAM then move only the touched 32-byte sectors.
                    let line_bytes = COALESCE_BYTES;
                    let sector = (cfg.sector_bytes as u64).clamp(4, COALESCE_BYTES);
                    self.lines.clear();
                    let mut m = gmask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let a = lane_addr[lane];
                        let line = a / line_bytes;
                        let bit = 1u64 << (((a % line_bytes) / sector) & 63);
                        match self.lines.iter_mut().find(|(l, _)| *l == line) {
                            Some(e) => e.1 |= bit,
                            None => self.lines.push((line, bit)),
                        }
                    }
                    let sectors: u64 = self.lines.iter().map(|(_, b)| b.count_ones() as u64).sum();
                    st.global_requested_bytes += nact * size;
                    st.global_transferred_bytes += sectors * sector;
                    if is_store {
                        st.global_store_insts += 1;
                        st.global_store_transactions += sectors;
                    } else if !is_atom {
                        st.global_load_insts += 1;
                        st.global_load_transactions += sectors;
                    } else {
                        st.global_atomic_transactions += sectors;
                    }
                    let mut done = t + 1;
                    let serialize = cfg.atomic_serialize_cycles as u64;
                    for i in 0..self.lines.len() {
                        let (line, bits) = self.lines[i];
                        // One segment per cycle through the LD/ST path.
                        let when = t + i as u64;
                        let mut b = bits;
                        while b != 0 {
                            let k = b.trailing_zeros() as u64;
                            b &= b - 1;
                            let a = line * line_bytes + k * sector;
                            let c = if is_atom {
                                // Read-modify-write at the L2; same-sector atomics
                                // from all warps/SMs serialize there.
                                let c = self.ms.access(self.l2, a, AccessKind::Read, pc as u64, when);
                                let mut ops = 0u64;
                                let mut mm = gmask;
                                while mm != 0 {
                                    let lane = mm.trailing_zeros() as usize;
                                    mm &= mm - 1;
                                    if lane_addr[lane] / sector == a / sector {
                                        ops += 1;
                                    }
                                }
                                let free = self.atom_free.entry(a / sector).or_insert(0);
                                let fin = c.max(*free) + ops.max(1) * serialize;
                                *free = fin;
                                fin
                            } else if is_store {
                                // L1 is write-through / no-write-allocate: stores go to L2.
                                self.ms.access(self.l2, a, AccessKind::Write, pc as u64, when)
                            } else {
                                self.ms.access(l1, a, AccessKind::Read, pc as u64, when)
                            };
                            done = done.max(c);
                        }
                    }
                    done_at = if is_atom { done } else { done + (maxsame - 1) * serialize };
                    busy = self.lines.len() as u64;
                } else {
                    st.shared_insts += 1;
                    let bank_bytes = cfg.shared_bank_bytes as u64;
                    let banks = cfg.shared_banks as u64;
                    let mut words: Vec<u64> = Vec::with_capacity(nact as usize);
                    let mut m = gmask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        words.push(lane_addr[lane] / bank_bytes);
                    }
                    words.sort_unstable();
                    words.dedup();
                    let mut per_bank = vec![0u32; banks as usize];
                    for &wd in &words {
                        per_bank[(wd % banks) as usize] += 1;
                    }
                    let degree = per_bank.iter().copied().max().unwrap_or(1).max(1) as u64;
                    st.shared_bank_conflicts += degree - 1;
                    done_at = t
                        + cfg.shared_latency as u64
                        + (degree - 1)
                        + (maxsame - 1) * cfg.atomic_serialize_cycles as u64;
                    busy = degree;
                }
                if let Some(d) = d {
                    w.reg_ready[d as usize] = done_at;
                    w.reg_mem[d as usize] = true;
                }
                w.drain_ready = w.drain_ready.max(done_at);
            }
            O::Bra => {
                st.branches += 1;
                let taken = gmask;
                let not_taken = mask & !taken;
                let top = w.stack.last_mut().unwrap();
                if taken == 0 {
                    top.pc += 1;
                } else if not_taken == 0 {
                    top.pc = ins.target;
                } else {
                    st.divergent_branches += 1;
                    top.pc = ins.reconv;
                    let r = ins.reconv;
                    w.stack.push(Entry { pc: pc as u32 + 1, rpc: r, mask: not_taken });
                    w.stack.push(Entry { pc: ins.target, rpc: r, mask: taken });
                }
                while let Some(top) = w.stack.last() {
                    if top.pc == top.rpc {
                        w.stack.pop();
                    } else {
                        break;
                    }
                }
                res.done = w.stack.is_empty();
                res.busy = busy;
                return Ok(res);
            }
            O::Exit => {
                for e in w.stack.iter_mut() {
                    e.mask &= !gmask;
                }
                if let Some(top) = w.stack.last_mut() {
                    if top.mask != 0 {
                        top.pc += 1;
                    }
                }
                while let Some(top) = w.stack.last() {
                    if top.mask == 0 || top.pc == top.rpc {
                        w.stack.pop();
                    } else {
                        break;
                    }
                }
                res.done = w.stack.is_empty();
                return Ok(res);
            }
            O::Bar => {
                res.barrier = true;
            }
            O::Membar | O::Nop => {}
        }
        advance(&mut w.stack);
        res.done = w.stack.is_empty();
        res.busy = busy;
        Ok(res)
    }

    /// Account statistics for `n` cycles starting at `t` with per-cycle reasons.
    fn account(&mut self, smi: usize, t: u64, n: u64, r: &StallBreakdown, issued: u64) {
        let interval = self.cfg.timeline_interval;
        let sm = &mut self.sms[smi];
        let nw = sm.nwarps as u64;
        if nw > 0 {
            sm.active_cycles += n;
            sm.warp_cycles += nw * n;
        }
        self.stats.stalls.add_scaled(r, n);
        if interval == 0 {
            return;
        }
        let mut t0 = t;
        let mut left = n;
        let mut first = true;
        while left > 0 {
            let until = (t0 + left).min(sm.tl.next_boundary);
            let kk = until - t0;
            sm.tl.warp_cycles += nw * kk;
            sm.tl.cycles += kk;
            sm.tl.stalls.add_scaled(r, kk);
            if first {
                sm.tl.issued += issued;
                first = false;
            }
            if until == sm.tl.next_boundary {
                let acc = std::mem::take(&mut sm.tl);
                self.stats.timeline.push(TimelineSample {
                    cycle: until,
                    sm: sm.id,
                    active_warps: acc.warp_cycles as f64 / acc.cycles.max(1) as f64,
                    issued: acc.issued,
                    stalls: acc.stalls,
                });
                sm.tl.next_boundary = until + interval;
            }
            t0 = until;
            left -= kk;
        }
    }

    pub(crate) fn run(mut self) -> SimResult<LaunchStats> {
        let nsm = self.sms.len();
        // Blocks are dispatched round-robin over the SMs, at most
        // `cta_dispatch_per_cycle` per SM per cycle, starting after the
        // kernel launch overhead.
        let launch = self.cfg.kernel_launch_latency as u64;
        let mut t: u64 = 0;
        let mut per_sm: Vec<(StallBreakdown, u32)> = vec![(StallBreakdown::default(), 0); nsm];
        loop {
            if self.next_block >= self.total_blocks && self.sms.iter().all(|s| s.nwarps == 0) {
                break;
            }
            if self.cfg.max_cycles > 0 && t >= self.cfg.max_cycles {
                return Err(SimError::Other(format!(
                    "kernel `{}` exceeded max_cycles = {}",
                    self.k.name, self.cfg.max_cycles
                )));
            }
            // Every memory request of this cycle is made at `t` or later.
            self.ms.advance(t);
            let mut progress = false;
            let mut next_event = u64::MAX;
            for (smi, slot) in per_sm.iter_mut().enumerate() {
                let (issued, ne, reasons) = self.sm_cycle(smi, t)?;
                progress |= issued > 0;
                next_event = next_event.min(ne);
                *slot = (reasons, issued);
            }
            if self.next_block < self.total_blocks {
                if t < launch {
                    next_event = next_event.min(launch);
                } else {
                    progress |= self.dispatch(t);
                }
            }
            let skip = if progress {
                0
            } else if next_event == u64::MAX {
                return Err(SimError::Other(format!(
                    "kernel `{}` deadlocked at cycle {t} (warps waiting at a barrier that can never complete?)",
                    self.k.name
                )));
            } else {
                next_event.saturating_sub(t + 1)
            };
            for (smi, (r, issued)) in per_sm.iter().enumerate() {
                self.account(smi, t, 1, r, *issued as u64);
                if skip > 0 {
                    let mut rr = *r;
                    rr.issued = 0;
                    self.account(smi, t + 1, skip, &rr, 0);
                }
            }
            t += 1 + skip;
        }
        // Flush partial timeline windows.
        if self.cfg.timeline_interval > 0 {
            for sm in &mut self.sms {
                if sm.tl.cycles > 0 {
                    let acc = std::mem::take(&mut sm.tl);
                    self.stats.timeline.push(TimelineSample {
                        cycle: t,
                        sm: sm.id,
                        active_warps: acc.warp_cycles as f64 / acc.cycles.max(1) as f64,
                        issued: acc.issued,
                        stalls: acc.stalls,
                    });
                }
            }
        }
        let st = &mut self.stats;
        st.cycles = t;
        st.ipc = st.warp_insts as f64 / t.max(1) as f64;
        st.ipc_per_sm = self.sms.iter().map(|s| s.warp_insts as f64 / t.max(1) as f64).collect();
        st.sm_active_cycles = self.sms.iter().map(|s| s.active_cycles).collect();
        st.sm_warp_insts = self.sms.iter().map(|s| s.warp_insts).collect();
        let wc: u64 = self.sms.iter().map(|s| s.warp_cycles).sum();
        let ac: u64 = self.sms.iter().map(|s| s.active_cycles).sum();
        st.achieved_occupancy = wc as f64 / (ac.max(1) as f64 * self.cfg.max_warps_per_sm as f64);
        st.simd_efficiency = self.lane_sum as f64 / (st.warp_insts.max(1) as f64 * self.ws as f64);
        st.coalescing_efficiency = if st.global_transferred_bytes == 0 {
            1.0
        } else {
            st.global_requested_bytes as f64 / st.global_transferred_bytes as f64
        };
        let mut l1 = crate::mem::CacheStats::default();
        for sm in &self.sms {
            let c = &self.ms.caches[sm.l1].stats;
            l1.accesses += c.accesses;
            l1.reads += c.reads;
            l1.writes += c.writes;
            l1.hits += c.hits;
            l1.misses += c.misses;
            l1.mshr_merges += c.mshr_merges;
            l1.mshr_stall_cycles += c.mshr_stall_cycles;
            l1.port_stall_cycles += c.port_stall_cycles;
            l1.writebacks += c.writebacks;
            l1.prefetches += c.prefetches;
            l1.useful_prefetches += c.useful_prefetches;
        }
        st.l1_hit_rate = if l1.accesses == 0 { 0.0 } else { l1.hits as f64 / l1.accesses as f64 };
        st.l1 = l1;
        st.l2 = self.ms.caches[self.l2].stats.clone();
        st.l2_hit_rate = if st.l2.accesses == 0 { 0.0 } else { st.l2.hits as f64 / st.l2.accesses as f64 };
        st.dram = self.ms.dram.stats.clone();
        Ok(self.stats)
    }
}

/// True if `[a, a+size)` lies inside one allocation (sorted by address).
#[inline]
fn in_alloc(allocs: &[(u64, u64)], a: u64, size: u64) -> bool {
    let i = allocs.partition_point(|&(base, _)| base <= a);
    i > 0 && {
        let (base, len) = allocs[i - 1];
        a + size <= base + len
    }
}
