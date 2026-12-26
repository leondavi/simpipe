//! RISC-V RV64GCV (+Zba/Zbb/Zbs/Zbc/Zicond/Zfh/Zicbom/Zicboz/Zicbop/
//! Zihintpause/Zcb/Zvfh) functional frontend with Linux user-mode emulation.

pub mod asm;
mod ckpt;
pub mod decode;
pub mod disasm;
pub mod fpu;
mod hwprobe;
mod spec;
mod valu;
mod vasm;
pub mod vector;
pub mod vtable;
pub mod vuops;

use decode::{decode, Inst, Op, RegFile};
use fpu::{Fmt, CNAN16, CNAN32, CNAN64, FLAG_NV};
use vector::VState;
use vuops::{VAccess, VPlan, VTiming};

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
pub use vector::VREG_BASE;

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
        Illegal | PAUSE => OpClass::Nop,
        MUL | MULH | MULHSU | MULHU | MULW | CLMUL | CLMULR | CLMULH => OpClass::IntMul,
        CBO_ZERO => OpClass::Store,
        // Data prefetches start an L1D fill; prefetch.i (instruction side) is
        // not modelled and executes as address generation only.
        PREFETCH_R | PREFETCH_W => OpClass::Prefetch,
        DIV | DIVU | REM | REMU | DIVW | DIVUW | REMW | REMUW => OpClass::IntDiv,
        o if o.is_amo() => OpClass::Atomic,
        SC_W | SC_D => OpClass::Atomic,
        o if o.is_load() => OpClass::Load,
        o if o.is_store() => OpClass::Store,
        BEQ | BNE | BLT | BGE | BLTU | BGEU => OpClass::Branch,
        JAL | JALR => OpClass::Jump,
        FADD_S | FSUB_S | FADD_D | FSUB_D | FADD_H | FSUB_H => OpClass::FpAdd,
        FMUL_S | FMUL_D | FMUL_H => OpClass::FpMul,
        FMADD_S | FMSUB_S | FNMSUB_S | FNMADD_S | FMADD_D | FMSUB_D | FNMSUB_D | FNMADD_D | FMADD_H | FMSUB_H
        | FNMSUB_H | FNMADD_H => OpClass::FpFma,
        FDIV_S | FDIV_D | FDIV_H => OpClass::FpDiv,
        FSQRT_S | FSQRT_D | FSQRT_H => OpClass::FpSqrt,
        FCVT_S_H | FCVT_H_S | FCVT_D_H | FCVT_H_D | FCVT_W_H | FCVT_WU_H | FCVT_L_H | FCVT_LU_H | FCVT_H_W
        | FCVT_H_WU | FCVT_H_L | FCVT_H_LU | FMV_X_H | FMV_H_X => OpClass::FpCvt,
        FSGNJ_H | FSGNJN_H | FSGNJX_H | FMIN_H | FMAX_H | FEQ_H | FLT_H | FLE_H | FCLASS_H => OpClass::FpMisc,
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

/// Carry-less product of two 64-bit values (Zbc).
fn clmul(a: u64, b: u64) -> u128 {
    let mut r = 0u128;
    for k in 0..64 {
        if (b >> k) & 1 != 0 {
            r ^= (a as u128) << k;
        }
    }
    r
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
    let mut dsts = [reg_of(fd, inst.rd), REG_NONE];
    if inst.op == Op::ECALL {
        // A syscall reads its number (a7) and arguments (a0..a5) and returns
        // its result in a0. Only three sources fit; as a serializing op every
        // older instruction has completed anyway, so a7, a0 and a1 suffice.
        srcs = [17, 10, 11];
        dsts[0] = 10;
    }
    let mut serialize = matches!(class, OpClass::System | OpClass::Fence);
    let mut class = class;
    if inst.op == Op::Cx {
        // `cx.setarg` is an integer move into the unit's argument register;
        // `cx.fence` reads and writes no register and serializes; a call
        // reads rs1 and rs2 and writes rd. Whether a call serializes is the
        // unit's setting (see `RiscvFrontend::decode_miss`).
        match inst.imm as u8 {
            decode::CX_SETARG => {
                class = OpClass::IntAlu;
                srcs = [reg_of(RegFile::X, inst.rs1), REG_NONE, REG_NONE];
                dsts = [REG_NONE; 2];
            }
            decode::CX_FENCE => {
                class = OpClass::custom(inst.rm);
                srcs = [REG_NONE; 3];
                dsts = [REG_NONE; 2];
                serialize = true;
            }
            _ => {
                class = OpClass::custom(inst.rm);
                srcs[2] = REG_NONE;
            }
        }
    }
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
/// Half-precision bits of a NaN-boxed register (canonical NaN otherwise).
#[inline]
fn unbox16(v: u64) -> u64 {
    if v >> 16 == 0xffff_ffff_ffff {
        v & 0xffff
    } else {
        CNAN16 as u64
    }
}
#[inline]
fn box16_bits(b: u64) -> u64 {
    0xffff_ffff_ffff_0000 | (b & 0xffff)
}
#[inline]
fn f64r(v: u64) -> f64 {
    f64::from_bits(v)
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

// ----------------------------------------------------------------- frontend

/// A custom unit's view of a hart's memory: the stores of an instruction
/// (self-modifying code and reservations stay coherent) and its faults.
struct FrontendMem<'a>(&'a mut RiscvFrontend);

impl crate::ext::UnitMemory for FrontendMem<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        self.0.mem.read_bytes(addr, out);
        if self.0.mem.has_fault() {
            Err(addr)
        } else {
            Ok(())
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        self.0.store_bytes(addr, data);
        if self.0.mem.has_fault() {
            Err(addr)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone)]
pub struct RiscvFrontend {
    pub x: [u64; 32],
    pub f: [u64; 32],
    pub pc: u64,
    pub fcsr: u32,
    /// Boxed so that the threads of a process can swap the shared memory
    /// and environment in cheaply (see [`crate::threads`]).
    pub mem: Box<GuestMemory>,
    pub env: Box<LinuxEnv>,
    instret: u64,
    exit: Option<i64>,
    reservation: Option<u64>,
    /// The last store-conditional failed (it wrote nothing).
    sc_failed: bool,
    tohost: Option<u64>,
    dcache: Box<[DEntry]>,
    /// Address range covering every decoded instruction, so that stores into
    /// code invalidate the decode cache (self-modifying code).
    code_lo: u64,
    code_hi: u64,
    /// CPU number reported by `getcpu` (see [`RiscvFrontend::set_hart_id`]).
    hart_id: u64,
    /// Address of a failed instruction fetch (unmapped memory).
    fetch_fault: Option<u64>,
    /// Architectural state saved while a wrong path executes (see `spec.rs`).
    spec_saved: Option<Box<RiscvFrontend>>,
    /// Vector registers and CSRs (part of the architectural state).
    pub v: VState,
    /// Timing plan of the last vector instruction and its element accesses.
    vplan: VPlan,
    vacc: Vec<VAccess>,
    /// Vector datapath and cache line sizes for vector micro-ops.
    vtiming: VTiming,
    /// Cache-block size of the Zicbom/Zicboz/Zicbop instructions (bytes).
    cbo_bytes: u64,
    /// The custom units of the core (`cx`), if any, and this hart's index
    /// within the core.
    custom: Option<crate::ext::CustomPort>,
    cx_hart: u32,
    /// Slots whose unit serializes (bit per slot).
    cx_serial: u8,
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
            env: Box::new(LinuxEnv::new(img.brk)),
            mem: Box::new(mem),
            instret: 0,
            exit: None,
            reservation: None,
            sc_failed: false,
            tohost: img.tohost,
            dcache: vec![EMPTY_DENTRY; DCACHE_SIZE].into_boxed_slice(),
            code_lo: u64::MAX,
            code_hi: 0,
            hart_id: 0,
            fetch_fault: None,
            spec_saved: None,
            v: VState::new(vector::DEFAULT_VLEN),
            vplan: VPlan::Nop,
            vacc: Vec::with_capacity(64),
            vtiming: VTiming { vlenb: vector::DEFAULT_VLEN / 8, datapath_bits: 128, line_bytes: 64 },
            cbo_bytes: 64,
            custom: None,
            cx_hart: 0,
            cx_serial: 0,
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

    /// Set the CPU number `getcpu` reports to an independent program (the
    /// global hardware thread index; 0 by default).
    pub fn set_hart_id(&mut self, id: u64) {
        self.hart_id = id;
    }

    /// Configure VLEN (bits), the vector datapath width (bits per beat) and
    /// the data-cache line size (the Zicbo* block size and the granule of
    /// vector memory micro-ops). Resets the vector state; call before running.
    pub fn set_uarch(&mut self, p: &crate::isa::UarchParams) {
        // A new VLEN resets the vector state (at process start it is the
        // reset state anyway); the same VLEN keeps it, so a program restored
        // from a checkpoint keeps its vector registers.
        if self.v.vlenb != (p.vlen / 8) as usize {
            self.v = VState::new(p.vlen);
        }
        self.vtiming = VTiming { vlenb: p.vlen / 8, datapath_bits: p.vec_datapath_bits, line_bytes: p.line_bytes };
        self.cbo_bytes = p.line_bytes as u64;
    }

    /// Unimplemented syscalls seen so far: syscall number -> count.
    pub fn unknown_syscalls(&self) -> &std::collections::BTreeMap<u64, u64> {
        self.env.unknown_syscalls()
    }

    /// Make an unimplemented syscall stop the simulation with an error
    /// instead of returning -ENOSYS.
    pub fn set_strict_syscalls(&mut self, on: bool) {
        self.env.set_strict(on);
    }

    #[inline(always)]
    fn fetch_entry(&mut self, pc: u64) -> DEntry {
        let slot = ((pc >> 1) as usize) & (DCACHE_SIZE - 1);
        // A thread's cache is allocated at its first miss (see `spawn_thread`).
        if let Some(&e) = self.dcache.get(slot) {
            if e.tag == pc {
                return e;
            }
        }
        self.decode_miss(pc, slot)
    }

    /// Decode and cache the instruction at `pc`. Fetching from an unmapped
    /// page yields an (uncached) illegal entry with the faulting address
    /// recorded in `fetch_fault`.
    #[cold]
    fn decode_miss(&mut self, pc: u64, slot: usize) -> DEntry {
        let word = self.mem.read_u32(pc);
        let inst = decode(word);
        let end = pc.wrapping_add(inst.len as u64);
        for a in [pc, end - 1] {
            if !self.mem.is_mapped(a) {
                self.fetch_fault = Some(a);
                return EMPTY_DENTRY;
            }
        }
        let mut e = make_entry(pc, inst);
        if inst.op == Op::Cx && inst.imm as u8 <= decode::CX_MAX_FUNC {
            e.serialize = self.cx_serial & (1 << (inst.rm & 3)) != 0;
        }
        if self.dcache.is_empty() {
            self.dcache = vec![EMPTY_DENTRY; DCACHE_SIZE].into_boxed_slice();
        }
        self.dcache[slot] = e;
        self.code_lo = self.code_lo.min(pc);
        self.code_hi = self.code_hi.max(end);
        e
    }

    /// Drop decoded instructions overlapping a store to [addr, addr+size).
    #[cold]
    fn invalidate_code(&mut self, addr: u64, size: u8) {
        let mut pc = (addr & !1).saturating_sub(2);
        while pc < addr + size as u64 {
            let slot = ((pc >> 1) as usize) & (DCACHE_SIZE - 1);
            if let Some(d) = self.dcache.get_mut(slot).filter(|d| d.tag == pc) {
                *d = EMPTY_DENTRY;
            }
            pc += 2;
        }
    }

    /// Read a CSR; `None` for CSRs that are not implemented (illegal instruction).
    /// cycle/mcycle count simulated core cycles and time counts simulated
    /// nanoseconds (a 1 GHz timebase, the clock of clock_gettime), both from
    /// the process's clock ([`crate::guest_time`]); instret/minstret count
    /// retired instructions.
    fn csr_read(&self, csr: u16) -> Option<u64> {
        if let Some(v) = self.vcsr_read(csr) {
            return Some(v);
        }
        Some(match csr {
            0x001 => (self.fcsr & 0x1f) as u64,
            0x002 => ((self.fcsr >> 5) & 7) as u64,
            0x003 => (self.fcsr & 0xff) as u64,
            // The user-level counters. Machine-mode CSRs (mcycle, minstret,
            // mhartid, misa, ...) trap in user mode, as under Linux.
            0xc00 => self.env.clock.cycles(self.instret),
            0xc01 => self.env.now_ns(self.instret),
            0xc02 => self.instret,
            _ => return None,
        })
    }

    fn csr_write(&mut self, csr: u16, v: u64) {
        match csr {
            0x001 => self.fcsr = (self.fcsr & !0x1f) | (v as u32 & 0x1f),
            0x002 => self.fcsr = (self.fcsr & !0xe0) | ((v as u32 & 7) << 5),
            0x003 => self.fcsr = v as u32 & 0xff,
            _ => {
                self.vcsr_write(csr, v);
            }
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
        if addr < self.code_hi && addr.wrapping_add(size as u64) > self.code_lo {
            self.invalidate_code(addr, size);
        }
        if let Some(r) = self.reservation {
            if r >> 3 == addr >> 3 {
                self.reservation = None;
            }
        }
        if Some(addr) == self.tohost && v != 0 && v & 1 == 1 {
            self.exit = Some((v >> 1) as i64);
        }
    }

    /// Write `data` at `addr` as the stores of an instruction would: code it
    /// overwrites is decoded again and an overlapping reservation is lost.
    fn store_bytes(&mut self, addr: u64, data: &[u8]) {
        self.mem.write_bytes(addr, data);
        let end = addr.wrapping_add(data.len() as u64);
        if addr < self.code_hi && end > self.code_lo {
            for (k, c) in data.chunks(128).enumerate() {
                self.invalidate_code(addr.wrapping_add(128 * k as u64), c.len() as u8);
            }
        }
        if let Some(r) = self.reservation {
            if r >> 3 >= addr >> 3 && r >> 3 <= end.wrapping_sub(1) >> 3 {
                self.reservation = None;
            }
        }
    }

    /// Execute `cx` (custom-0): a call of the slot's unit, `cx.setarg` or
    /// `cx.fence`. Returns the value for rd. On a wrong path nothing
    /// executes: no call, and `cx.setarg` changes nothing.
    #[cold]
    #[inline(never)]
    fn cx_exec(&mut self, i: &Inst, pc: u64, rs1: u64, rs2: u64) -> SimResult<u64> {
        if self.spec_saved.is_some() {
            return Ok(0);
        }
        let Some(port) = self.custom.take() else {
            return Err(SimError::Unsupported {
                pc,
                what: format!(
                    "custom instruction {} (no custom units are configured: custom.units; functional runs, \
                     `simpipe exec` and `execute()`, have none: use `simpipe run -c ARCH`)",
                    disasm::disasm(i, pc)
                ),
            });
        };
        let (hart, slot, seq) = (self.cx_hart, i.rm, Some(self.instret));
        let r = {
            let mut u = port.lock();
            match i.imm as u8 {
                decode::CX_SETARG => {
                    u.setarg(hart, slot, i.rs2, rs1);
                    Ok(0)
                }
                decode::CX_FENCE => u.fence(hart, slot, pc, seq, &mut FrontendMem(self)).map(|_| 0),
                f => u.call(hart, slot, f, rs1, rs2, pc, seq, &mut FrontendMem(self)),
            }
        };
        self.custom = Some(port);
        match r {
            Err(_) if self.mem.has_fault() => Err(self.mem.fault_error(pc)),
            r => r,
        }
    }

    /// One instruction: [`Frontend::step`] with `EMIT`, and without it the
    /// same execution with no micro-ops built ([`Frontend::step_untimed`]).
    #[inline(always)]
    fn step_impl<const EMIT: bool>(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        if self.exit.is_some() {
            return Ok(false);
        }
        self.sc_failed = false;
        let pc = self.pc;
        let e = self.fetch_entry(pc);
        if e.inst.op == Op::Illegal {
            self.mem.take_fault();
            if let Some(addr) = self.fetch_fault.take() {
                return Err(SimError::MemoryFault { pc, addr });
            }
            return Err(SimError::IllegalInstruction { pc, raw: e.inst.raw as u64 });
        }
        if e.inst.op.is_vector() {
            if !EMIT {
                out.clear();
            }
            return self.step_vector(&e.inst, pc, out);
        }
        let (npc, addr, taken) = self.exec(&e.inst, pc)?;
        if self.mem.has_fault() {
            return Err(self.mem.fault_error(pc));
        }
        if EMIT {
            Self::emit(&e, pc, self.instret, npc, addr, taken, self.cbo_bytes, out);
        }
        self.pc = npc;
        self.instret += 1;
        Ok(true)
    }

    /// The micro-ops of the scalar instruction `e` just executed at `pc`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn emit(e: &DEntry, pc: u64, seq: u64, npc: u64, addr: u64, taken: bool, cbo_bytes: u64, out: &mut Vec<MicroOp>) {
        let i = &e.inst;
        let mut u = MicroOp {
            pc,
            seq,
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
            OpClass::Store if i.op == Op::CBO_ZERO => {
                // One store per 128 bytes of the block (MemInfo sizes are u8).
                let n = cbo_bytes.div_ceil(128);
                for k in 0..n {
                    let size = (cbo_bytes - 128 * k).min(128) as u8;
                    let m = MemInfo { addr: addr + 128 * k, size };
                    out.push(MicroOp { mem: Some(m), uop_idx: k as u8, last_uop: k + 1 == n, ..u });
                }
                return;
            }
            OpClass::Load | OpClass::Store | OpClass::Atomic => {
                u.mem = Some(MemInfo { addr, size: i.op.mem_size() });
            }
            OpClass::Prefetch => u.mem = Some(MemInfo { addr, size: 1 }),
            OpClass::Branch => {
                u.branch = Some(BranchInfo { kind: BranchKind::Cond, taken, target: pc.wrapping_add(i.imm as u64) });
            }
            OpClass::Jump => {
                u.branch = Some(BranchInfo { kind: jump_kind(i), taken: true, target: npc });
            }
            _ => {}
        }
        out.push(u);
    }

    /// Execute a vector instruction and append its micro-ops.
    #[cold]
    #[inline(never)]
    fn step_vector(&mut self, i: &Inst, pc: u64, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        match i.op {
            Op::VSETVLI | Op::VSETIVLI | Op::VSETVL => {
                let vl = self.exec_vset(i);
                if i.rd != 0 {
                    self.x[i.rd as usize] = vl;
                }
            }
            Op::VLOAD => self.exec_vmem(i, pc, false)?,
            Op::VSTORE => self.exec_vmem(i, pc, true)?,
            _ => self.exec_varith(i, pc)?,
        }
        if self.mem.has_fault() {
            return Err(self.mem.fault_error(pc));
        }
        let t = MicroOp { pc, seq: self.instret, inst_bytes: i.len, ..Default::default() };
        let acc: &[VAccess] = if matches!(self.vplan, VPlan::Mem(_)) { &self.vacc } else { &[] };
        vuops::emit(&self.vplan, acc, self.vtiming, t, out);
        self.pc = pc.wrapping_add(i.len as u64);
        self.instret += 1;
        Ok(true)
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
            // The model executes one instruction at a time in program order on a
            // single hart, so every fence is trivially satisfied. The FENCE
            // pred/succ sets, FENCE.TSO and the aq/rl bits of atomics are ignored;
            // timing models conservatively treat each fence as a full
            // serialization point (see `make_entry`).
            FENCE | PAUSE => {}
            FENCE_I => self.dcache.fill(EMPTY_DENTRY),
            Cx => {
                let v = self.cx_exec(i, pc, rs1, rs2)?;
                wr!(v)
            }
            ECALL if self.x[17] == hwprobe::RISCV_HWPROBE => {
                let a = [self.x[10], self.x[11], self.x[12], self.x[13], self.x[14]];
                self.x[10] = self.hwprobe(a) as u64;
            }
            ECALL => {
                let num = self.x[17];
                if num == crate::syscall::nr::RISCV_FLUSH_ICACHE {
                    self.dcache.fill(EMPTY_DENTRY);
                }
                let a = [self.x[10], self.x[11], self.x[12], self.x[13], self.x[14], self.x[15]];
                match self.env.syscall(num, a, &mut self.mem, self.instret) {
                    SysOutcome::Ret(v) => self.x[10] = v as u64,
                    SysOutcome::Exit(c) => self.exit = Some(c),
                }
                if num == crate::syscall::nr::GETCPU {
                    crate::isa::report_cpu(&self.env, &mut self.mem, a[0], self.hart_id);
                }
                if let Some(what) = self.env.take_strict_error() {
                    return Err(SimError::Unsupported { pc, what });
                }
                if let Some(e) = self.env.take_unit_error(pc) {
                    return Err(e);
                }
            }
            // Linux delivers SIGTRAP, whose default action ends the process:
            // exit status 128 + 5, as for other fatal signals.
            EBREAK => self.exit = Some(128 + SIGTRAP),
            CSRRW | CSRRS | CSRRC | CSRRWI | CSRRSI | CSRRCI => {
                let csr = i.csr();
                let illegal = SimError::IllegalInstruction { pc, raw: i.raw as u64 };
                let old = self.csr_read(csr).ok_or_else(|| illegal.clone())?;
                let src = if matches!(i.op, CSRRWI | CSRRSI | CSRRCI) { i.rs1 as u64 } else { rs1 };
                // csrrs/csrrc with rs1 = x0 (or a zero immediate) do not write.
                let (new, write) = match i.op {
                    CSRRW | CSRRWI => (src, true),
                    CSRRS | CSRRSI => (old | src, i.rs1 != 0),
                    _ => (old & !src, i.rs1 != 0),
                };
                // csr[11:10] == 3: read-only CSR.
                if write && csr >> 10 == 3 {
                    return Err(illegal);
                }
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
                misaligned_atomic(pc, addr, i.op.mem_size())?;
                let v =
                    if i.op == LR_W { self.mem.read_u32(addr) as i32 as i64 as u64 } else { self.mem.read_u64(addr) };
                self.reservation = Some(addr);
                wr!(v);
            }
            SC_W | SC_D => {
                addr = rs1;
                misaligned_atomic(pc, addr, i.op.mem_size())?;
                let ok = self.reservation == Some(addr);
                if ok {
                    let size = i.op.mem_size();
                    self.store(addr, size, rs2);
                    wr!(0);
                } else {
                    wr!(1);
                }
                self.sc_failed = !ok;
                self.reservation = None;
            }
            op if op.is_amo() => {
                addr = rs1;
                let size = op.mem_size();
                misaligned_atomic(pc, addr, size)?;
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
            // ---------------- Zbs
            BCLR => wr!(rs1 & !(1u64 << (rs2 & 63))),
            BCLRI => wr!(rs1 & !(1u64 << (imm & 63))),
            BEXT => wr!((rs1 >> (rs2 & 63)) & 1),
            BEXTI => wr!((rs1 >> (imm & 63)) & 1),
            BINV => wr!(rs1 ^ (1u64 << (rs2 & 63))),
            BINVI => wr!(rs1 ^ (1u64 << (imm & 63))),
            BSET => wr!(rs1 | (1u64 << (rs2 & 63))),
            BSETI => wr!(rs1 | (1u64 << (imm & 63))),
            // ---------------- Zbc
            CLMUL => wr!(clmul(rs1, rs2) as u64),
            CLMULH => wr!((clmul(rs1, rs2) >> 64) as u64),
            CLMULR => wr!((clmul(rs1, rs2) >> 63) as u64),
            // ---------------- Zicbom / Zicboz / Zicbop
            CBO_ZERO => {
                addr = rs1 & !(self.cbo_bytes - 1);
                for k in (0..self.cbo_bytes).step_by(8) {
                    self.store(addr + k, (self.cbo_bytes - k).min(8) as u8, 0);
                }
            }
            // The functional memory is coherent and holds no cached copies:
            // clean, flush and invalidate (performed as flush) change nothing.
            CBO_CLEAN | CBO_FLUSH | CBO_INVAL => addr = rs1,
            PREFETCH_I | PREFETCH_R | PREFETCH_W => addr = rs1.wrapping_add(imm as u64),
            // ---------------- Zfh loads/stores
            FLH => {
                addr = rs1.wrapping_add(imm as u64);
                self.f[rd] = box16_bits(self.mem.read_u16(addr) as u64);
            }
            FSH => {
                addr = rs1.wrapping_add(imm as u64);
                let v = self.f[i.rs2 as usize] & 0xffff;
                self.store(addr, 2, v);
            }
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
        // Widened single-precision operands (exact) and signaling-NaN tests.
        let (sa, sb, sc) = (a32 as f64, b32 as f64, c32 as f64);
        let sn2 = is_snan32(a32) || is_snan32(b32);
        let sn3 = sn2 || is_snan32(c32);
        let dn2 = is_snan64(a64) || is_snan64(b64);
        let dn3 = dn2 || is_snan64(c64);
        let rm = self.frm(i.rm);
        // Reserved rounding modes (static 5/6, or frm >= 5 with dyn) are illegal.
        if rm > 4 && has_rm(i.op) {
            return Err(SimError::IllegalInstruction { pc: self.pc, raw: i.raw as u64 });
        }
        let mut flags = 0u32;
        // With round-to-nearest and NX already raised (it is sticky), a finite
        // host result above the smallest normal is the IEEE result and raises
        // nothing new: it implies finite operands, no NV/DZ/OF, and no UF.
        let quick = rm == 0 && self.fcsr & fpu::FLAG_NX != 0;
        macro_rules! quick_s {
            ($host:expr) => {{
                if quick {
                    let r: f32 = $host;
                    if r.is_finite() && r.abs() > f32::MIN_POSITIVE {
                        self.f[rd] = box32_bits(r.to_bits());
                        return Ok(());
                    }
                }
            }};
        }
        macro_rules! quick_d {
            ($host:expr) => {{
                if quick {
                    let r: f64 = $host;
                    if r.is_finite() && r.abs() > f64::MIN_POSITIVE {
                        self.f[rd] = r.to_bits();
                        return Ok(());
                    }
                }
            }};
        }
        macro_rules! wr_s {
            ($r:expr) => {{
                let (bits, fl): (u64, u32) = $r;
                flags |= fl;
                self.f[rd] = box32_bits(bits as u32);
            }};
        }
        macro_rules! wr_d {
            ($r:expr) => {{
                let (bits, fl): (u64, u32) = $r;
                flags |= fl;
                self.f[rd] = bits;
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
            FADD_S | FSUB_S | FMUL_S | FDIV_S | FSQRT_S | FMADD_S | FMSUB_S | FNMSUB_S | FNMADD_S => {
                quick_s!(match i.op {
                    FADD_S => a32 + b32,
                    FSUB_S => a32 - b32,
                    FMUL_S => a32 * b32,
                    FDIV_S => a32 / b32,
                    FSQRT_S => a32.sqrt(),
                    FMADD_S => a32.mul_add(b32, c32),
                    FMSUB_S => a32.mul_add(b32, -c32),
                    FNMSUB_S => (-a32).mul_add(b32, c32),
                    _ => (-a32).mul_add(b32, -c32),
                })
            }
            FADD_D | FSUB_D | FMUL_D | FDIV_D | FSQRT_D | FMADD_D | FMSUB_D | FNMSUB_D | FNMADD_D => {
                quick_d!(match i.op {
                    FADD_D => a64 + b64,
                    FSUB_D => a64 - b64,
                    FMUL_D => a64 * b64,
                    FDIV_D => a64 / b64,
                    FSQRT_D => a64.sqrt(),
                    FMADD_D => a64.mul_add(b64, c64),
                    FMSUB_D => a64.mul_add(b64, -c64),
                    FNMSUB_D => (-a64).mul_add(b64, c64),
                    _ => (-a64).mul_add(b64, -c64),
                })
            }
            _ => {}
        }
        match i.op {
            FADD_S => wr_s!(fpu::add(sa, sb, sn2, Fmt::S, rm)),
            FSUB_S => wr_s!(fpu::add(sa, -sb, sn2, Fmt::S, rm)),
            FMUL_S => wr_s!(fpu::mul(sa, sb, sn2, Fmt::S, rm)),
            FDIV_S => wr_s!(fpu::div(sa, sb, sn2, Fmt::S, rm)),
            FSQRT_S => wr_s!(fpu::sqrt(sa, is_snan32(a32), Fmt::S, rm)),
            FMADD_S => wr_s!(fpu::fma(sa, sb, sc, sn3, Fmt::S, rm)),
            FMSUB_S => wr_s!(fpu::fma(sa, sb, -sc, sn3, Fmt::S, rm)),
            FNMSUB_S => wr_s!(fpu::fma(-sa, sb, sc, sn3, Fmt::S, rm)),
            FNMADD_S => wr_s!(fpu::fma(-sa, sb, -sc, sn3, Fmt::S, rm)),
            FADD_D => wr_d!(fpu::add(a64, b64, dn2, Fmt::D, rm)),
            FSUB_D => wr_d!(fpu::add(a64, -b64, dn2, Fmt::D, rm)),
            FMUL_D => wr_d!(fpu::mul(a64, b64, dn2, Fmt::D, rm)),
            FDIV_D => wr_d!(fpu::div(a64, b64, dn2, Fmt::D, rm)),
            FSQRT_D => wr_d!(fpu::sqrt(a64, is_snan64(a64), Fmt::D, rm)),
            FMADD_D => wr_d!(fpu::fma(a64, b64, c64, dn3, Fmt::D, rm)),
            FMSUB_D => wr_d!(fpu::fma(a64, b64, -c64, dn3, Fmt::D, rm)),
            FNMSUB_D => wr_d!(fpu::fma(-a64, b64, c64, dn3, Fmt::D, rm)),
            FNMADD_D => wr_d!(fpu::fma(-a64, b64, -c64, dn3, Fmt::D, rm)),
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
            FCVT_S_D => wr_s!(fpu::narrow(a64, is_snan64(a64), rm)),
            FCVT_D_S => {
                // Exact; NaNs become the canonical NaN.
                flags |= if is_snan32(a32) { FLAG_NV } else { 0 };
                self.f[rd] = if a32.is_nan() { CNAN64 } else { sa.to_bits() };
            }
            FCVT_W_S | FCVT_WU_S | FCVT_L_S | FCVT_LU_S | FCVT_W_D | FCVT_WU_D | FCVT_L_D | FCVT_LU_D => {
                let v = if matches!(i.op, FCVT_W_S | FCVT_WU_S | FCVT_L_S | FCVT_LU_S) { sa } else { a64 };
                let (signed, bits) = match i.op {
                    FCVT_W_S | FCVT_W_D => (true, 32),
                    FCVT_WU_S | FCVT_WU_D => (false, 32),
                    FCVT_L_S | FCVT_L_D => (true, 64),
                    _ => (false, 64),
                };
                let (r, f) = fpu::to_int(v, rm, signed, bits);
                flags |= f;
                xwr!(r);
            }
            FCVT_S_W => wr_s!(fpu::from_int(xa as i32 as i128, Fmt::S, rm)),
            FCVT_S_WU => wr_s!(fpu::from_int(xa as u32 as i128, Fmt::S, rm)),
            FCVT_S_L => wr_s!(fpu::from_int(xa as i64 as i128, Fmt::S, rm)),
            FCVT_S_LU => wr_s!(fpu::from_int(xa as i128, Fmt::S, rm)),
            FCVT_D_W => wr_d!(fpu::from_int(xa as i32 as i128, Fmt::D, rm)),
            FCVT_D_WU => wr_d!(fpu::from_int(xa as u32 as i128, Fmt::D, rm)),
            FCVT_D_L => wr_d!(fpu::from_int(xa as i64 as i128, Fmt::D, rm)),
            FCVT_D_LU => wr_d!(fpu::from_int(xa as i128, Fmt::D, rm)),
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
            op if is_half_op(op) => flags |= self.exec_fp_h(i, rm),
            _ => return Err(SimError::IllegalInstruction { pc: self.pc, raw: i.raw as u64 }),
        }
        self.fcsr |= flags;
        Ok(())
    }
}

/// A Zfh instruction handled by [`RiscvFrontend::exec_fp_h`].
fn is_half_op(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        FMADD_H
            | FMSUB_H
            | FNMSUB_H
            | FNMADD_H
            | FADD_H
            | FSUB_H
            | FMUL_H
            | FDIV_H
            | FSQRT_H
            | FSGNJ_H
            | FSGNJN_H
            | FSGNJX_H
            | FMIN_H
            | FMAX_H
            | FCVT_S_H
            | FCVT_H_S
            | FCVT_D_H
            | FCVT_H_D
            | FCVT_W_H
            | FCVT_WU_H
            | FCVT_L_H
            | FCVT_LU_H
            | FCVT_H_W
            | FCVT_H_WU
            | FCVT_H_L
            | FCVT_H_LU
            | FMV_X_H
            | FMV_H_X
            | FEQ_H
            | FLT_H
            | FLE_H
            | FCLASS_H
    )
}

impl RiscvFrontend {
    /// Execute a half-precision (Zfh) instruction with rounding mode `rm`;
    /// returns the exception flags.
    fn exec_fp_h(&mut self, i: &Inst, rm: u8) -> u32 {
        use Op::*;
        let h = Fmt::H;
        let rd = i.rd as usize;
        let (fa, fb, fc) = (self.f[i.rs1 as usize], self.f[i.rs2 as usize], self.f[i.rs3 as usize]);
        let xa = self.x[i.rs1 as usize];
        let (ha, hb, hc) = (unbox16(fa), unbox16(fb), unbox16(fc));
        let (va, vb, vc) = (fpu::to_f64(ha, h), fpu::to_f64(hb, h), fpu::to_f64(hc, h));
        let sn = |b: u64| fpu::is_snan_bits(b, h);
        let (sn2, sn3) = (sn(ha) || sn(hb), sn(ha) || sn(hb) || sn(hc));
        let wr = |me: &mut Self, (bits, fl): (u64, u32)| {
            me.f[rd] = box16_bits(bits);
            fl
        };
        let xwr = |me: &mut Self, v: u64| {
            if rd != 0 {
                me.x[rd] = v;
            }
        };
        match i.op {
            FADD_H => wr(self, fpu::add(va, vb, sn2, h, rm)),
            FSUB_H => wr(self, fpu::add(va, -vb, sn2, h, rm)),
            FMUL_H => wr(self, fpu::mul(va, vb, sn2, h, rm)),
            FDIV_H => wr(self, fpu::div(va, vb, sn2, h, rm)),
            FSQRT_H => wr(self, fpu::sqrt(va, sn(ha), h, rm)),
            FMADD_H => wr(self, fpu::fma(va, vb, vc, sn3, h, rm)),
            FMSUB_H => wr(self, fpu::fma(va, vb, -vc, sn3, h, rm)),
            FNMSUB_H => wr(self, fpu::fma(-va, vb, vc, sn3, h, rm)),
            FNMADD_H => wr(self, fpu::fma(-va, vb, -vc, sn3, h, rm)),
            FSGNJ_H => wr(self, ((ha & 0x7fff) | (hb & 0x8000), 0)),
            FSGNJN_H => wr(self, ((ha & 0x7fff) | (!hb & 0x8000), 0)),
            FSGNJX_H => wr(self, (ha ^ (hb & 0x8000), 0)),
            FMIN_H | FMAX_H => wr(self, fpu::minmax_bits(ha, hb, h, i.op == FMAX_H)),
            FCVT_S_H => {
                // Exact; NaNs become the canonical NaN.
                let (bits, fl) = if fpu::is_nan_bits(ha, h) {
                    (CNAN32 as u64, if sn(ha) { FLAG_NV } else { 0 })
                } else {
                    ((va as f32).to_bits() as u64, 0)
                };
                self.f[rd] = box32_bits(bits as u32);
                fl
            }
            FCVT_D_H => {
                let (bits, fl) = if fpu::is_nan_bits(ha, h) {
                    (CNAN64, if sn(ha) { FLAG_NV } else { 0 })
                } else {
                    (va.to_bits(), 0)
                };
                self.f[rd] = bits;
                fl
            }
            FCVT_H_S => {
                let a = unbox32(fa);
                wr(self, fpu::narrow_to(a as f64, is_snan32(a), h, rm))
            }
            FCVT_H_D => {
                let a = f64r(fa);
                wr(self, fpu::narrow_to(a, is_snan64(a), h, rm))
            }
            FCVT_W_H | FCVT_WU_H | FCVT_L_H | FCVT_LU_H => {
                let (signed, bits) = match i.op {
                    FCVT_W_H => (true, 32),
                    FCVT_WU_H => (false, 32),
                    FCVT_L_H => (true, 64),
                    _ => (false, 64),
                };
                let (r, f) = fpu::to_int(va, rm, signed, bits);
                xwr(self, r);
                f
            }
            FCVT_H_W => wr(self, fpu::from_int(xa as i32 as i128, h, rm)),
            FCVT_H_WU => wr(self, fpu::from_int(xa as u32 as i128, h, rm)),
            FCVT_H_L => wr(self, fpu::from_int(xa as i64 as i128, h, rm)),
            FCVT_H_LU => wr(self, fpu::from_int(xa as i128, h, rm)),
            FMV_X_H => {
                xwr(self, fa as u16 as i16 as i64 as u64);
                0
            }
            FMV_H_X => wr(self, (xa & 0xffff, 0)),
            FEQ_H | FLT_H | FLE_H => {
                let c = match i.op {
                    FEQ_H => fpu::Cmp::Eq,
                    FLT_H => fpu::Cmp::Lt,
                    _ => fpu::Cmp::Le,
                };
                let (r, f) = fpu::compare_bits(ha, hb, h, c);
                xwr(self, r as u64);
                f
            }
            _ => {
                xwr(self, fpu::fclass_bits(ha, h));
                0
            }
        }
    }
}

/// Whether an FP instruction has a rounding-mode field.
fn has_rm(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        FADD_H
            | FSUB_H
            | FMUL_H
            | FDIV_H
            | FSQRT_H
            | FMADD_H
            | FMSUB_H
            | FNMSUB_H
            | FNMADD_H
            | FCVT_S_H
            | FCVT_H_S
            | FCVT_D_H
            | FCVT_H_D
            | FCVT_W_H
            | FCVT_WU_H
            | FCVT_L_H
            | FCVT_LU_H
            | FCVT_H_W
            | FCVT_H_WU
            | FCVT_H_L
            | FCVT_H_LU
            | FADD_S
            | FSUB_S
            | FMUL_S
            | FDIV_S
            | FSQRT_S
            | FMADD_S
            | FMSUB_S
            | FNMSUB_S
            | FNMADD_S
            | FADD_D
            | FSUB_D
            | FMUL_D
            | FDIV_D
            | FSQRT_D
            | FMADD_D
            | FMSUB_D
            | FNMSUB_D
            | FNMADD_D
            | FCVT_W_S
            | FCVT_WU_S
            | FCVT_L_S
            | FCVT_LU_S
            | FCVT_S_W
            | FCVT_S_WU
            | FCVT_S_L
            | FCVT_S_LU
            | FCVT_S_D
            | FCVT_D_S
            | FCVT_W_D
            | FCVT_WU_D
            | FCVT_L_D
            | FCVT_LU_D
            | FCVT_D_W
            | FCVT_D_WU
            | FCVT_D_L
            | FCVT_D_LU
    )
}

impl Frontend for RiscvFrontend {
    fn set_hart_id(&mut self, id: u64) {
        RiscvFrontend::set_hart_id(self, id);
    }
    fn unknown_syscalls(&self) -> std::collections::BTreeMap<u64, u64> {
        RiscvFrontend::unknown_syscalls(self).clone()
    }
    fn set_strict_syscalls(&mut self, on: bool) {
        RiscvFrontend::set_strict_syscalls(self, on);
    }

    fn attach_gpu(&mut self, dev: crate::hetero::DeviceHandle) {
        self.env.gpu = Some(dev);
    }

    fn isa(&self) -> Isa {
        Isa::Riscv
    }

    #[inline]
    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        self.step_impl::<true>(out)
    }

    fn step_untimed(&mut self, scratch: &mut Vec<MicroOp>) -> SimResult<bool> {
        self.step_impl::<false>(scratch)
    }

    fn exit_code(&self) -> Option<i64> {
        self.arch().exit
    }
    fn set_uarch(&mut self, p: &crate::isa::UarchParams) {
        RiscvFrontend::set_uarch(self, p);
    }
    fn arch_int_regs(&self) -> u32 {
        crate::types::Isa::Riscv.arch_regs().0
    }
    fn arch_fp_regs(&self) -> u32 {
        crate::types::Isa::Riscv.arch_regs().1
    }
    fn arch_vec_regs(&self) -> u32 {
        crate::types::Isa::Riscv.arch_regs().2
    }
    fn vlen_bits(&self) -> u32 {
        self.v.vlenb as u32 * 8
    }
    fn cache_block_bytes(&self) -> u32 {
        self.cbo_bytes as u32
    }
    fn pc(&self) -> Addr {
        self.arch().pc
    }
    fn instret(&self) -> u64 {
        self.arch().instret
    }
    fn disasm(&mut self, pc: Addr) -> (String, u8) {
        let mut w = [0u8; 4];
        self.mem.peek_bytes(pc, &mut w);
        let word = u32::from_le_bytes(w);
        let inst = decode(word);
        (disasm::disasm(&inst, pc), inst.len)
    }
    fn output(&self) -> &[u8] {
        &self.env.stdout
    }
    fn output_capture(&self) -> Option<&crate::syscall::capture::OutputCapture> {
        Some(&self.env.stdout)
    }
    fn regs(&self) -> Vec<RegValue> {
        if let Some(saved) = self.spec_saved.as_deref() {
            return saved.regs();
        }
        let mut v: Vec<RegValue> = Vec::with_capacity(66);
        v.push(RegValue { name: "pc".into(), value: self.pc });
        for (n, r) in ABI_NAMES.iter().zip(self.x.iter()) {
            v.push(RegValue { name: n.to_string(), value: *r });
        }
        for (n, r) in FABI_NAMES.iter().zip(self.f.iter()) {
            v.push(RegValue { name: n.to_string(), value: *r });
        }
        v.push(RegValue { name: "fcsr".into(), value: self.fcsr as u64 });
        for (n, c) in [
            ("vl", vector::csr::VL),
            ("vtype", vector::csr::VTYPE),
            ("vstart", vector::csr::VSTART),
            ("vxrm", vector::csr::VXRM),
            ("vxsat", vector::csr::VXSAT),
            ("vlenb", vector::csr::VLENB),
        ] {
            v.push(RegValue { name: n.into(), value: self.vcsr_read(c).unwrap_or(0) });
        }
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
        } else if r < VREG_BASE + 32 {
            format!("v{}", r - VREG_BASE)
        } else {
            format!("r{r}")
        }
    }
    fn roi_events(&self) -> &[(u64, bool)] {
        &self.env.roi_events
    }

    fn guest_clock(&mut self) -> Option<&mut crate::guest_time::GuestClock> {
        Some(&mut self.env.clock)
    }

    fn save_checkpoint(&self, e: &mut crate::checkpoint::Enc) -> Result<(), String> {
        // Only architectural state is saved: never during a wrong path (whose
        // registers and store overlay are speculative).
        if self.spec_saved.is_some() {
            return Err("a program on a wrong path cannot be checkpointed".into());
        }
        if self.env.gpu.is_some() {
            return Err("a process with an attached GPU (heterogeneous mode) cannot be checkpointed: the \
                        device state is not saved"
                .into());
        }
        if self.custom.is_some() {
            return Err("custom units' state is not saved in checkpoints".into());
        }
        self.save_state(e);
        Ok(())
    }

    fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        self.env.written_files()
    }

    fn attach_custom(&mut self, port: crate::ext::CustomPort, hart: u32) {
        self.cx_serial = port.lock().serialize_mask();
        self.env.custom = Some((port.clone(), hart));
        self.custom = Some(port);
        self.cx_hart = hart;
        // Calls decoded before now take the units' serialization.
        self.dcache.fill(EMPTY_DENTRY);
    }

    fn custom_timing(&self, seq: u64, slot: u8, lines: &mut Vec<u64>) -> Option<crate::ext::CxTiming> {
        self.custom.as_ref()?.lock().timing_of(self.cx_hart, slot, seq, lines)
    }

    fn spec_enter(&mut self, pc: Addr) -> bool {
        self.wp_enter(pc)
    }
    fn spec_step(&mut self, out: &mut Vec<MicroOp>) -> bool {
        self.wp_step(out)
    }
    fn spec_redirect(&mut self, pc: Addr) {
        self.wp_redirect(pc)
    }
    fn spec_exit(&mut self) {
        self.wp_exit()
    }
    fn thread_parts(&mut self) -> Option<crate::isa::ThreadParts<'_>> {
        Some(crate::isa::ThreadParts { mem: &mut self.mem, env: &mut self.env })
    }
    fn spawn_thread(&mut self, stack: u64, tls: Option<u64>) -> Option<Box<dyn Frontend>> {
        // Copy everything but the shared state (left empty in the copy) and
        // the decode cache: the child allocates its own at its first fetch,
        // so creating a thread does not copy the parent's.
        let mem = std::mem::take(&mut self.mem);
        let env = std::mem::replace(&mut self.env, Box::new(LinuxEnv::new(0)));
        let dcache = std::mem::take(&mut self.dcache);
        let spec = self.spec_saved.take();
        let mut child = Box::new(self.clone());
        self.mem = mem;
        self.env = env;
        self.dcache = dcache;
        self.spec_saved = spec;
        child.x[10] = 0;
        if stack != 0 {
            child.x[2] = stack;
        }
        if let Some(tp) = tls {
            child.x[4] = tp;
        }
        child.reservation = None;
        Some(child)
    }
    fn set_syscall_return(&mut self, value: i64) {
        self.x[10] = value as u64;
    }
    fn reservation(&self) -> Option<Addr> {
        self.reservation
    }
    fn clear_reservation(&mut self) {
        self.reservation = None;
    }
    fn store_suppressed(&self) -> bool {
        self.sc_failed
    }
}

#[cfg(test)]
mod vtests;

/// SIGTRAP, raised by `ebreak`.
const SIGTRAP: i64 = 5;

/// LR, SC and AMOs need a naturally aligned address: a misaligned one
/// raises an address-misaligned exception, which Linux reports as SIGBUS
/// (it does not emulate misaligned atomics, as it does plain accesses).
fn misaligned_atomic(pc: Addr, addr: Addr, size: u8) -> SimResult<()> {
    if addr & (size as u64 - 1) == 0 {
        return Ok(());
    }
    Err(SimError::Other(format!("RISC-V misaligned atomic: {size}-byte access to 0x{addr:x} at pc 0x{pc:x} (SIGBUS)")))
}

#[cfg(test)]
mod tests {
    use super::fpu::{FLAG_DZ, FLAG_NX, FLAG_OF, FLAG_UF};
    use super::*;

    /// Assemble `src`, let `setup` adjust the initial state, run to completion.
    fn run_with(src: &str, setup: impl FnOnce(&mut RiscvFrontend)) -> RiscvFrontend {
        let p = asm::assemble(src).unwrap_or_else(|e| panic!("{e}"));
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        setup(&mut fe);
        crate::isa::run_functional(&mut fe, 1_000_000).unwrap_or_else(|e| panic!("{e}"));
        fe
    }

    fn run(src: &str) -> RiscvFrontend {
        run_with(src, |_| {})
    }

    /// Run one instruction (followed by ebreak) with x/f registers preset.
    fn one(inst: &str, x: &[(usize, u64)], f: &[(usize, u64)]) -> RiscvFrontend {
        run_with(&format!("{inst}\nebreak"), |fe| {
            for &(r, v) in x {
                fe.x[r] = v;
            }
            for &(r, v) in f {
                fe.f[r] = v;
            }
        })
    }

    fn s(v: f32) -> u64 {
        box32_bits(v.to_bits())
    }
    fn d(v: f64) -> u64 {
        v.to_bits()
    }
    const CNAN_S: u64 = 0xffff_ffff_7fc0_0000;

    #[test]
    fn m_extension_corner_cases() {
        let min = i64::MIN as u64;
        let cases: &[(&str, u64, u64, u64)] = &[
            ("div", 7, 0, u64::MAX),
            ("divu", 7, 0, u64::MAX),
            ("rem", 7, 0, 7),
            ("remu", 7, 0, 7),
            ("div", min, u64::MAX, min),
            ("rem", min, u64::MAX, 0),
            ("divw", 7, 0, u64::MAX),
            ("divuw", 7, 0, u64::MAX),
            ("remw", 0xffff_ffff_8000_0007, 0, 0xffff_ffff_8000_0007),
            ("remuw", 0x1_8000_0007, 0, 0xffff_ffff_8000_0007),
            ("divw", 0x8000_0000, u64::MAX, 0xffff_ffff_8000_0000),
            ("remw", 0x8000_0000, u64::MAX, 0),
            ("divuw", 0xffff_fffe, 1, 0xffff_ffff_ffff_fffe),
            ("mulw", 0x7fff_ffff, 2, 0xffff_ffff_ffff_fffe),
            ("mulh", u64::MAX, u64::MAX, 0),
            ("mulhu", u64::MAX, u64::MAX, u64::MAX - 1),
            ("mulhsu", u64::MAX, u64::MAX, u64::MAX),
            ("mulh", min, min, 1 << 62),
        ];
        for &(op, a, b, want) in cases {
            let fe = one(&format!("{op} a0, a1, a2"), &[(11, a), (12, b)], &[]);
            assert_eq!(fe.x[10], want, "{op} {a:#x}, {b:#x}");
        }
    }

    #[test]
    fn w_ops_and_jalr() {
        let fe = one("srliw a0, a1, 0", &[(11, 0x8000_0000)], &[]);
        assert_eq!(fe.x[10], 0xffff_ffff_8000_0000);
        let fe = one("srliw a0, a1, 1", &[(11, 0xffff_ffff_0000_0000)], &[]);
        assert_eq!(fe.x[10], 0);
        let fe = one("sraiw a0, a1, 4", &[(11, 0x0000_0000_8000_0000)], &[]);
        assert_eq!(fe.x[10], 0xffff_ffff_f800_0000);
        let fe = one("addw a0, a1, a2", &[(11, 0x7fff_ffff), (12, 1)], &[]);
        assert_eq!(fe.x[10], 0xffff_ffff_8000_0000);
        // jalr clears bit 0 of the target.
        let fe = run("la t0, tgt\naddi t0, t0, 1\njalr ra, 0(t0)\nli a0, 1\nebreak\ntgt: li a0, 2\nebreak");
        assert_eq!(fe.x[10], 2);
    }

    #[test]
    fn a_extension() {
        let prog = "la t0, buf\n{body}\nebreak\n.data\n.align 3\nbuf: .dword {init}";
        let run_amo = |body: &str, init: u64| run(&prog.replace("{body}", body).replace("{init}", &init.to_string()));
        // amoadd.w returns the sign-extended old value and wraps in 32 bits.
        let fe = run_amo("li a1, 1\namoadd.w a0, a1, (t0)\nld a2, 0(t0)", 0x7fff_ffff);
        assert_eq!((fe.x[10], fe.x[12]), (0x7fff_ffff, 0x8000_0000));
        let fe = run_amo("li a1, 0\namoor.w a0, a1, (t0)", 0x8000_0000);
        assert_eq!(fe.x[10], 0xffff_ffff_8000_0000);
        // amomin.w (signed) vs amominu.w (unsigned) on 0xffffffff and 1.
        let fe = run_amo("li a1, 1\namomin.w a0, a1, (t0)\nlwu a2, 0(t0)", 0xffff_ffff);
        assert_eq!((fe.x[10], fe.x[12]), (u64::MAX, 0xffff_ffff));
        let fe = run_amo("li a1, 1\namominu.w a0, a1, (t0)\nlwu a2, 0(t0)", 0xffff_ffff);
        assert_eq!(fe.x[12], 1);
        let fe = run_amo("li a1, -1\namomax.d a0, a1, (t0)\nld a2, 0(t0)", 5);
        assert_eq!(fe.x[12], 5);
        let fe = run_amo("li a1, -1\namomaxu.d a0, a1, (t0)\nld a2, 0(t0)", 5);
        assert_eq!(fe.x[12], u64::MAX);
        // LR/SC: success returns 0, a second SC fails (reservation consumed).
        let fe = run_amo("lr.d a0, (t0)\nli a1, 9\nsc.d a2, a1, (t0)\nsc.d a3, a1, (t0)\nld a4, 0(t0)", 3);
        assert_eq!((fe.x[10], fe.x[12], fe.x[13], fe.x[14]), (3, 0, 1, 9));
        // SC without a reservation fails and does not store.
        let fe = run_amo("li a1, 9\nsc.w a2, a1, (t0)\nld a4, 0(t0)", 3);
        assert_eq!((fe.x[12], fe.x[14]), (1, 3));
        // A store to the reserved address breaks the reservation.
        let fe = run_amo("lr.w a0, (t0)\nsw zero, 0(t0)\nli a1, 9\nsc.w a2, a1, (t0)", 3);
        assert_eq!(fe.x[12], 1);
        // lr.w sign-extends.
        let fe = run_amo("lr.w a0, (t0)", 0xffff_fff0);
        assert_eq!(fe.x[10], 0xffff_ffff_ffff_fff0);
    }

    #[test]
    fn zba_zbb_zicond() {
        let m = u64::MAX;
        let cases: &[(&str, u64, u64, u64)] = &[
            ("add.uw a0, a1, a2", 0xffff_ffff_8000_0000, 1, 0x8000_0001),
            ("sh1add.uw a0, a1, a2", 0xffff_ffff_8000_0000, 1, 0x1_0000_0001),
            ("sh2add.uw a0, a1, a2", 0x1_0000_0001, 0, 4),
            ("sh3add.uw a0, a1, a2", 0xffff_ffff, 8, 0x7_ffff_ffff + 1),
            ("sh2add a0, a1, a2", 3, 1, 13),
            ("zext.w a0, a1", m, 0, 0xffff_ffff),
            ("slli.uw a0, a1, 4", 0xffff_ffff_8000_0001, 0, 0x8_0000_0010),
            ("clz a0, a1", 1, 0, 63),
            ("clz a0, a1", 0, 0, 64),
            ("ctz a0, a1", 0, 0, 64),
            ("clzw a0, a1", 0xffff_ffff_0000_0001, 0, 31),
            ("ctzw a0, a1", 0xffff_ffff_0000_0000, 0, 32),
            ("cpop a0, a1", m, 0, 64),
            ("cpopw a0, a1", m, 0, 32),
            ("orc.b a0, a1", 0x0001_0000_8000_0100, 0, 0x00ff_0000_ff00_ff00),
            ("rev8 a0, a1", 0x0102_0304_0506_0708, 0, 0x0807_0605_0403_0201),
            ("rol a0, a1, a2", 0x8000_0000_0000_0001, 1, 3),
            ("ror a0, a1, a2", 3, 1, 0x8000_0000_0000_0001),
            ("rolw a0, a1, a2", 0x4000_0000, 1, 0xffff_ffff_8000_0000),
            ("rorw a0, a1, a2", 1, 1, 0xffff_ffff_8000_0000),
            ("roriw a0, a1, 1", 1, 0, 0xffff_ffff_8000_0000),
            ("rori a0, a1, 4", 0x10, 0, 1),
            ("sext.b a0, a1", 0x80, 0, 0xffff_ffff_ffff_ff80),
            ("sext.h a0, a1", 0x8000, 0, 0xffff_ffff_ffff_8000),
            ("zext.h a0, a1", m, 0, 0xffff),
            ("min a0, a1, a2", m, 1, m),
            ("minu a0, a1, a2", m, 1, 1),
            ("max a0, a1, a2", m, 1, 1),
            ("maxu a0, a1, a2", m, 1, m),
            ("andn a0, a1, a2", 0xff, 0x0f, 0xf0),
            ("orn a0, a1, a2", 0, m - 1, 1),
            ("xnor a0, a1, a2", 0xff, 0x0f, !0xf0),
            ("czero.eqz a0, a1, a2", 5, 0, 0),
            ("czero.eqz a0, a1, a2", 5, 1, 5),
            ("czero.nez a0, a1, a2", 5, 0, 5),
            ("czero.nez a0, a1, a2", 5, 1, 0),
        ];
        for &(inst, a, b, want) in cases {
            let fe = one(inst, &[(11, a), (12, b)], &[]);
            assert_eq!(fe.x[10], want, "{inst} {a:#x} {b:#x}");
        }
    }

    #[test]
    fn csr_semantics() {
        // fcsr / frm / fflags aliasing.
        let fe = run(
            "li t0, 0xff\ncsrw fcsr, t0\ncsrr a0, frm\ncsrr a1, fflags\nli t0, 2\ncsrw frm, t0\ncsrr a2, fcsr\nebreak",
        );
        assert_eq!((fe.x[10], fe.x[11], fe.x[12]), (7, 0x1f, 0x5f));
        // csrrs/csrrc with rs1 = x0 read without writing (and fcsr upper bits read as 0).
        let fe = run(
            "li t0, 0x1ff\ncsrw fcsr, t0\ncsrrs a0, fcsr, zero\ncsrrc a1, fflags, zero\ncsrrsi a2, fflags, 0\nebreak",
        );
        assert_eq!((fe.x[10], fe.x[11], fe.x[12]), (0xff, 0x1f, 0x1f));
        // instret counts retired instructions (cycle and time follow it).
        let fe = run("nop\nnop\nrdinstret a0\nrdcycle a1\nrdtime a2\nebreak");
        assert_eq!((fe.x[10], fe.x[11], fe.x[12]), (2, 3, 4));
    }

    #[test]
    fn csr_write_to_read_only_traps() {
        let p = asm::assemble("li t0, 1\ncsrw cycle, t0\nebreak").unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        let r = crate::isa::run_functional(&mut fe, 100);
        assert!(matches!(r, Err(SimError::IllegalInstruction { .. })), "{r:?}");
    }

    #[test]
    fn getcpu_reports_hart() {
        let src = "addi sp, sp, -16\nmv a0, sp\nli a1, 0\nli a2, 0\nli a7, 168\necall\nlw a0, 0(sp)\nebreak";
        let fe = run_with(src, |fe| fe.set_hart_id(3));
        assert_eq!(fe.x[10], 3);
    }

    #[test]
    fn machine_csrs_trap_in_user_mode() {
        for inst in [
            "csrr a0, mhartid",
            "csrr a0, mcycle",
            "csrr a0, minstret",
            "csrr a0, misa",
            "csrr a0, mvendorid",
            "csrw mcycle, a0",
            "csrw mscratch, a0",
        ] {
            let p = asm::assemble(&format!("{inst}\nebreak")).unwrap_or_else(|e| panic!("{inst}: {e}"));
            let mut mem = GuestMemory::new();
            let img = p.load(&mut mem);
            let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
            let r = crate::isa::run_functional(&mut fe, 100);
            assert!(matches!(r, Err(SimError::IllegalInstruction { .. })), "{inst}: {r:?}");
        }
    }

    #[test]
    fn ebreak_ends_the_program_as_sigtrap() {
        let fe = run("li a0, 0\nebreak\nli a0, 9");
        assert_eq!((fe.x[10], fe.exit_code()), (0, Some(128 + 5)));
    }

    #[test]
    fn misaligned_atomics_fault() {
        for inst in
            ["lr.w a0, (a1)", "lr.d a0, (a1)", "sc.w a0, a2, (a1)", "amoadd.w a0, a2, (a1)", "amoswap.d a0, a2, (a1)"]
        {
            let src = format!("la a1, buf\naddi a1, a1, 2\n{inst}\nebreak\n.data\n.align 3\nbuf: .dword 0, 0");
            let p = asm::assemble(&src).unwrap();
            let mut mem = GuestMemory::new();
            let img = p.load(&mut mem);
            let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
            let r = crate::isa::run_functional(&mut fe, 100);
            assert!(matches!(&r, Err(SimError::Other(m)) if m.contains("misaligned atomic")), "{inst}: {r:?}");
        }
        // Aligned ones still work, including a 4-byte AMO at a 4-byte offset.
        let fe = run("la a1, buf\naddi a1, a1, 4\nli a2, 5\namoadd.w a0, a2, (a1)\nlw a3, 0(a1)\nebreak\n.data\n.align 3\nbuf: .dword 0, 0");
        assert_eq!(fe.x[13], 5);
    }

    #[test]
    fn nan_boxing() {
        // Single-precision operands that are not NaN-boxed read as the canonical NaN.
        let unboxed_one = 0x0000_0000_3f80_0000;
        let fe = one("fadd.s fa0, fa1, fa2", &[], &[(11, unboxed_one), (12, s(1.0))]);
        assert_eq!(fe.f[10], CNAN_S);
        let fe = one("fsgnj.s fa0, fa1, fa2", &[], &[(11, unboxed_one), (12, s(-1.0))]);
        assert_eq!(fe.f[10], 0xffff_ffff_ffc0_0000);
        let fe = one("fclass.s a0, fa1", &[], &[(11, unboxed_one)]);
        assert_eq!(fe.x[10], 1 << 9);
        // fmv.x.w moves the low bits unchanged (sign-extended), boxed or not.
        let fe = one("fmv.x.w a0, fa1", &[], &[(11, 0x1234_5678_8765_4321)]);
        assert_eq!(fe.x[10], 0xffff_ffff_8765_4321);
        let fe = one("fmv.w.x fa0, a1", &[(11, 0x1234_5678_3f80_0000)], &[]);
        assert_eq!(fe.f[10], s(1.0));
        // Canonical NaN generation: 0/0 and inf-inf.
        let fe = one("fdiv.d fa0, fa1, fa1", &[], &[(11, d(0.0))]);
        assert_eq!((fe.f[10], fe.fcsr), (0x7ff8_0000_0000_0000, FLAG_NV));
        let fe = one("fsub.s fa0, fa1, fa1", &[], &[(11, s(f32::INFINITY))]);
        assert_eq!((fe.f[10], fe.fcsr), (CNAN_S, FLAG_NV));
    }

    #[test]
    fn fcvt_rounding_and_saturation() {
        let w = |inst: &str, v: u64, frm: u32| {
            let fe = run_with(&format!("{inst}\nebreak"), |fe| {
                fe.f[11] = v;
                fe.fcsr = frm << 5;
            });
            (fe.x[10], fe.fcsr & 0x1f)
        };
        // rne, rtz, rdn, rup, rmm on 2.5 and -2.5.
        for (rm, p, n) in [("rne", 2, -2i64), ("rtz", 2, -2), ("rdn", 2, -3), ("rup", 3, -2), ("rmm", 3, -3)] {
            assert_eq!(w(&format!("fcvt.w.s a0, fa1, {rm}"), s(2.5), 0), (p as u64, FLAG_NX), "{rm}");
            assert_eq!(w(&format!("fcvt.l.d a0, fa1, {rm}"), d(-2.5), 0), (n as u64, FLAG_NX), "{rm}");
        }
        // Dynamic rounding mode from frm (rup).
        assert_eq!(w("fcvt.w.s a0, fa1", s(2.1), 3), (3, FLAG_NX));
        assert_eq!(w("fcvt.w.d a0, fa1, dyn", d(-2.1), 2), ((-3i64) as u64, FLAG_NX));
        // Saturation: NaN -> largest positive; out-of-range values clamp with NV only.
        assert_eq!(w("fcvt.w.s a0, fa1, rtz", CNAN_S, 0), (0x7fff_ffff, FLAG_NV));
        assert_eq!(w("fcvt.wu.s a0, fa1, rtz", CNAN_S, 0), (u64::MAX, FLAG_NV));
        assert_eq!(w("fcvt.l.d a0, fa1, rtz", d(f64::NAN), 0), (i64::MAX as u64, FLAG_NV));
        assert_eq!(w("fcvt.lu.d a0, fa1, rtz", d(f64::NAN), 0), (u64::MAX, FLAG_NV));
        assert_eq!(w("fcvt.w.s a0, fa1, rtz", s(f32::NEG_INFINITY), 0), (0xffff_ffff_8000_0000, FLAG_NV));
        assert_eq!(w("fcvt.w.d a0, fa1, rtz", d(3e9), 0), (0x7fff_ffff, FLAG_NV));
        assert_eq!(w("fcvt.wu.d a0, fa1, rtz", d(-1.0), 0), (0, FLAG_NV));
        assert_eq!(w("fcvt.wu.d a0, fa1, rtz", d(-0.5), 0), (0, FLAG_NX));
        assert_eq!(w("fcvt.wu.d a0, fa1, rtz", d(5e9), 0), (u64::MAX, FLAG_NV));
        assert_eq!(w("fcvt.wu.d a0, fa1, rtz", d(4e9), 0), (0xffff_ffff_ee6b_2800, 0));
        assert_eq!(w("fcvt.l.d a0, fa1, rtz", d(9.223_372_036_854_776e18), 0), (i64::MAX as u64, FLAG_NV));
        assert_eq!(w("fcvt.lu.s a0, fa1, rtz", s(-0.0), 0), (0, 0));
    }

    #[test]
    fn fp_arith_rounding_modes() {
        let run_fp = |inst: &str, f: &[(usize, u64)], frm: u32| {
            let fe = run_with(&format!("{inst}\nebreak"), |fe| {
                for &(r, v) in f {
                    fe.f[r] = v;
                }
                fe.fcsr = frm << 5;
            });
            (fe.f[10], fe.fcsr & 0x1f)
        };
        let tiny = s(2f32.powi(-24));
        let up = s(1.0 + 2f32.powi(-23));
        // 1 + 2^-24 is a tie: RNE keeps 1.0, RUP/RMM go up; NX in all modes.
        assert_eq!(run_fp("fadd.s fa0, fa1, fa2, rne", &[(11, s(1.0)), (12, tiny)], 0), (s(1.0), FLAG_NX));
        assert_eq!(run_fp("fadd.s fa0, fa1, fa2, rup", &[(11, s(1.0)), (12, tiny)], 0), (up, FLAG_NX));
        assert_eq!(run_fp("fadd.s fa0, fa1, fa2, rmm", &[(11, s(1.0)), (12, tiny)], 0), (up, FLAG_NX));
        assert_eq!(run_fp("fadd.s fa0, fa1, fa2", &[(11, s(1.0)), (12, tiny)], 3), (up, FLAG_NX));
        // 1/3 in double precision, RTZ vs RUP.
        let third = 1.0f64 / 3.0;
        assert_eq!(run_fp("fdiv.d fa0, fa1, fa2, rtz", &[(11, d(1.0)), (12, d(3.0))], 0), (d(third), FLAG_NX));
        assert_eq!(
            run_fp("fdiv.d fa0, fa1, fa2, rup", &[(11, d(1.0)), (12, d(3.0))], 0),
            (d(third.next_up()), FLAG_NX)
        );
        // Exact results raise no flag.
        assert_eq!(run_fp("fmul.d fa0, fa1, fa2", &[(11, d(1.5)), (12, d(2.0))], 0), (d(3.0), 0));
        // Overflow and underflow.
        assert_eq!(run_fp("fmul.d fa0, fa1, fa1", &[(11, d(f64::MAX))], 0), (d(f64::INFINITY), FLAG_OF | FLAG_NX));
        assert_eq!(run_fp("fmul.s fa0, fa1, fa1, rtz", &[(11, s(f32::MAX))], 0), (s(f32::MAX), FLAG_OF | FLAG_NX));
        assert_eq!(run_fp("fmul.d fa0, fa1, fa1", &[(11, d(1e-200))], 0), (d(0.0), FLAG_UF | FLAG_NX));
        // Division by zero.
        assert_eq!(run_fp("fdiv.s fa0, fa1, fa2", &[(11, s(1.0)), (12, s(-0.0))], 0), (s(f32::NEG_INFINITY), FLAG_DZ));
        // sqrt(-1) is invalid; sqrt(-0) = -0.
        assert_eq!(run_fp("fsqrt.d fa0, fa1", &[(11, d(-1.0))], 0), (0x7ff8_0000_0000_0000, FLAG_NV));
        assert_eq!(run_fp("fsqrt.s fa0, fa1", &[(11, s(-0.0))], 0), (s(-0.0), 0));
        // x - x = -0 when rounding down.
        assert_eq!(run_fp("fsub.d fa0, fa1, fa1, rdn", &[(11, d(1.25))], 0), (d(-0.0), 0));
        // Conversions with rounding mode and NX.
        let fe = run_with("fcvt.s.w fa0, a1, rtz\nfcvt.s.l fa1, a2, rup\nfcvt.d.lu fa2, a3, rdn\nebreak", |fe| {
            fe.x[11] = (1 << 24) + 3;
            fe.x[12] = (1 << 24) + 1;
            fe.x[13] = u64::MAX;
        });
        assert_eq!((fe.f[10], fe.f[11], fe.f[12]), (s(16_777_218.0), s(16_777_218.0), 0x43ef_ffff_ffff_ffff));
        assert_eq!(fe.fcsr, FLAG_NX);
        assert_eq!(run_fp("fcvt.s.d fa0, fa1, rup", &[(11, d(1.0 + 2f64.powi(-30)))], 0), (up, FLAG_NX));
        assert_eq!(run_fp("fcvt.s.d fa0, fa1", &[(11, d(1e300))], 0), (s(f32::INFINITY), FLAG_OF | FLAG_NX));
        assert_eq!(run_fp("fcvt.d.s fa0, fa1", &[(11, box32_bits(0x7f80_0001))], 0), (0x7ff8_0000_0000_0000, FLAG_NV));
    }

    #[test]
    fn invalid_rounding_mode_traps() {
        // frm = 5 is reserved: a dynamic-rounding instruction must trap.
        let p = asm::assemble("fadd.d fa0, fa1, fa2\nebreak").unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        fe.fcsr = 5 << 5;
        let r = crate::isa::run_functional(&mut fe, 100);
        assert!(matches!(r, Err(SimError::IllegalInstruction { .. })), "{r:?}");
    }

    #[test]
    fn fp_misc_semantics() {
        let snan_s = box32_bits(0x7f80_0001);
        let qnan_s = CNAN_S;
        let f = |inst: &str, a: u64, b: u64| {
            let fe = one(inst, &[], &[(11, a), (12, b)]);
            (fe.f[10], fe.x[10], fe.fcsr)
        };
        // fmin/fmax: -0 < +0, a single NaN operand is ignored, sNaN raises NV.
        assert_eq!(f("fmin.s fa0, fa1, fa2", s(0.0), s(-0.0)).0, s(-0.0));
        assert_eq!(f("fmax.s fa0, fa1, fa2", s(-0.0), s(0.0)).0, s(0.0));
        assert_eq!(f("fmin.d fa0, fa1, fa2", d(-0.0), d(0.0)).0, d(-0.0));
        let r = f("fmin.s fa0, fa1, fa2", snan_s, s(1.0));
        assert_eq!((r.0, r.2), (s(1.0), FLAG_NV));
        let r = f("fmax.s fa0, fa1, fa2", qnan_s, qnan_s);
        assert_eq!((r.0, r.2), (CNAN_S, 0));
        let r = f("fmax.d fa0, fa1, fa2", d(f64::NAN), d(2.0));
        assert_eq!((r.0, r.2), (d(2.0), 0));
        // Comparisons: feq is quiet, flt/fle signal on any NaN.
        let r = f("feq.s a0, fa1, fa2", qnan_s, s(1.0));
        assert_eq!((r.1, r.2), (0, 0));
        let r = f("feq.s a0, fa1, fa2", snan_s, s(1.0));
        assert_eq!((r.1, r.2), (0, FLAG_NV));
        let r = f("flt.d a0, fa1, fa2", d(f64::NAN), d(1.0));
        assert_eq!((r.1, r.2), (0, FLAG_NV));
        let r = f("fle.d a0, fa1, fa2", d(-0.0), d(0.0));
        assert_eq!((r.1, r.2), (1, 0));
        // fclass.
        for (v, bit) in [
            (d(f64::NEG_INFINITY), 0),
            (d(-1.0), 1),
            (d(-f64::MIN_POSITIVE / 2.0), 2),
            (d(-0.0), 3),
            (d(0.0), 4),
            (d(f64::MIN_POSITIVE / 2.0), 5),
            (d(1.0), 6),
            (d(f64::INFINITY), 7),
            (0x7ff0_0000_0000_0001, 8),
            (0x7ff8_0000_0000_0000, 9),
        ] {
            assert_eq!(f("fclass.d a0, fa1", v, 0).1, 1 << bit, "{v:#x}");
        }
        // Sign injection.
        assert_eq!(f("fsgnjn.d fa0, fa1, fa2", d(2.0), d(3.0)).0, d(-2.0));
        assert_eq!(f("fsgnjx.d fa0, fa1, fa2", d(-2.0), d(-3.0)).0, d(2.0));
        assert_eq!(f("fsgnj.s fa0, fa1, fa2", s(2.0), s(-0.0)).0, s(-2.0));
        // fflags accrue across instructions.
        let fe = run_with("fdiv.d fa0, fa1, fa2\nfadd.d fa0, fa3, fa4\nebreak", |fe| {
            fe.f[11] = d(1.0);
            fe.f[12] = d(0.0);
            fe.f[13] = d(1.0);
            fe.f[14] = d(1e-30);
        });
        assert_eq!(fe.fcsr, FLAG_DZ | FLAG_NX);
    }

    #[test]
    fn fma_family() {
        let f = |inst: &str, a: u64, b: u64, c: u64| {
            let fe = one(inst, &[], &[(11, a), (12, b), (13, c)]);
            (fe.f[10], fe.fcsr)
        };
        assert_eq!(f("fmadd.s fa0, fa1, fa2, fa3", s(1.0), s(2.0), s(3.0)).0, s(5.0));
        assert_eq!(f("fmsub.s fa0, fa1, fa2, fa3", s(1.0), s(2.0), s(3.0)).0, s(-1.0));
        assert_eq!(f("fnmsub.s fa0, fa1, fa2, fa3", s(1.0), s(2.0), s(3.0)).0, s(1.0));
        assert_eq!(f("fnmadd.s fa0, fa1, fa2, fa3", s(1.0), s(2.0), s(3.0)).0, s(-5.0));
        assert_eq!(f("fnmadd.d fa0, fa1, fa2, fa3", d(0.0), d(1.0), d(0.0)).0, d(-0.0));
        assert_eq!(f("fmsub.d fa0, fa1, fa2, fa3", d(0.0), d(1.0), d(0.0)).0, d(0.0));
        // inf * 0 + qNaN raises NV.
        assert_eq!(
            f("fmadd.d fa0, fa1, fa2, fa3", d(f64::INFINITY), d(0.0), d(f64::NAN)),
            (0x7ff8_0000_0000_0000, FLAG_NV)
        );
        // Single rounding: (1 + 2^-23)^2 - 1 = 2^-22 + 2^-46 exactly representable? No: needs 25 bits.
        let a = s(1.0 + 2f32.powi(-23));
        let (r, fl) = f("fmadd.s fa0, fa1, fa2, fa3, rtz", a, a, s(-1.0));
        assert_eq!((r, fl), (s(2f32.powi(-22)), FLAG_NX));
    }

    #[test]
    fn compressed_decode_edge_cases() {
        use decode::decode16;
        // c.addi4spn with a zero immediate (and the all-zero halfword) is illegal.
        assert_eq!(decode16(0x0000).op, Op::Illegal);
        assert_eq!(decode16(0x0004).op, Op::Illegal);
        // c.lui with rd = x2 is c.addi16sp: 0x6141 = addi sp, sp, 16.
        let i = decode16(0x6141);
        assert_eq!((i.op, i.rd, i.rs1, i.imm), (Op::ADDI, 2, 2, 16));
        // c.addi16sp with a zero immediate is reserved.
        assert_eq!(decode16(0x6101).op, Op::Illegal);
        // c.jr with rs1 = x0 is reserved.
        assert_eq!(decode16(0x8002).op, Op::Illegal);
        // c.addiw with rd = x0 is reserved.
        assert_eq!(decode16(0x2005).op, Op::Illegal);
        // c.ebreak / c.jalr / c.add share the encoding space.
        assert_eq!(decode16(0x9002).op, Op::EBREAK);
        let i = decode16(0x9082);
        assert_eq!((i.op, i.rd, i.rs1), (Op::JALR, 1, 1));
        let i = decode16(0x952e);
        assert_eq!((i.op, i.rd, i.rs1, i.rs2), (Op::ADD, 10, 10, 11));
        // c.mv with rd = x0 is a HINT (executes as a no-op), not illegal.
        let i = decode16(0x802a);
        assert_eq!((i.op, i.rd), (Op::ADD, 0));
        // c.mv a0, a1 disassembles as GNU objdump prints it; the 32-bit
        // add a0, zero, a1 keeps its name.
        assert_eq!(disasm::disasm(&decode16(0x852e), 0), "mv a0, a1");
        assert_eq!(disasm::disasm(&decode::decode32(0x00b0_0533), 0), "add a0, zero, a1");
        assert_eq!(disasm::disasm(&decode16(0x952e), 0), "add a0, a0, a1");
        // Shifts: c.slli a0, 63; c.srai s1, 32.
        let i = decode16(0x157e);
        assert_eq!((i.op, i.rd, i.imm), (Op::SLLI, 10, 63));
        let i = decode16(0x9481);
        assert_eq!((i.op, i.rd, i.imm), (Op::SRAI, 9, 32));
    }

    #[test]
    fn self_modifying_store_invalidates_decode_cache() {
        // Run `li a0, 1` at `patch`, overwrite it with `li a0, 2` (0x00200513)
        // and run it again without fence.i: the new instruction executes.
        let fe = run(
            "li s1, 0\nla t0, patch\nli t1, 0x00200513\nloop:\npatch: li a0, 1\nadd s1, s1, a0\nsw t1, 0(t0)\nli t2, 2\naddi s2, s2, 1\nblt s2, t2, loop\nebreak",
        );
        assert_eq!(fe.x[9], 3);
    }

    #[test]
    fn fetch_from_unmapped_memory_faults() {
        let p = asm::assemble("li t0, 0x100000000\njr t0").unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        let r = crate::isa::run_functional(&mut fe, 100);
        assert_eq!(r, Err(SimError::MemoryFault { pc: 0x1_0000_0000, addr: 0x1_0000_0000 }));
    }

    #[test]
    fn ecall_uop_reads_syscall_registers_and_writes_a0() {
        let ecall = decode(0x0000_0073);
        let u = uop_template(0x1000, &ecall);
        assert_eq!((u.srcs, u.dsts, u.serialize), ([17, 10, 11], [10, REG_NONE], true));
        // x0 is never a dependency, FP registers are offset by FREG_BASE.
        let u = uop_template(0x1000, &decode(0x0000_0013)); // nop
        assert_eq!((u.srcs, u.dsts), ([REG_NONE; 3], [REG_NONE; 2]));
        let u = uop_template(0x1000, &decode(0x00b5_7553)); // fadd.s fa0, fa0, fa1
        assert_eq!((u.srcs, u.dsts), ([FREG_BASE + 10, FREG_BASE + 11, REG_NONE], [FREG_BASE + 10, REG_NONE]));
    }

    #[test]
    fn fence_and_flush() {
        // Fences assemble with their ordering sets and execute.
        let fe = run("fence r, rw\nfence.tso\nfence\nfence.i\nli a0, 1\nebreak");
        assert_eq!(fe.x[10], 1);
    }
}
