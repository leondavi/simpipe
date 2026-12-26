//! x86-64 functional frontend (research-grade, 64-bit user mode).
//!
//! The emulator executes Linux user-mode x86-64 code (integer ISA, common
//! SSE/SSE2 scalar and packed operations under every MXCSR mode, the x87
//! FPU except its transcendentals, string instructions) and cracks
//! every CISC instruction into RISC-like micro-ops the way a modern x86
//! decoder does, so the out-of-order model sees a realistic uop stream:
//!
//! * reg-reg ALU                → 1 uop
//! * load-op (`add rax,[m]`)    → Load(tmp) + ALU
//! * read-modify-write          → Load(tmp) + ALU(tmp) + Store
//! * `push`                     → 1 Store uop
//! * `pop`                      → 1 Load uop writing the register
//! * `call`                     → Store(return address) + Jump(Call)
//! * `ret`                      → Load(tmp) + Jump(Return, reads tmp)
//! * `leave`                    → ALU (rsp = rbp) + Load (rbp)
//!
//! Like real x86 cores, a *stack engine* tracks RSP at decode: the implicit
//! RSP updates of push/pop/call/ret create no register dependencies, so
//! back-to-back stack operations do not serialize on RSP. Explicit RSP
//! reads/writes (e.g. `sub rsp, 32`, `mov rbp, rsp`) are ordinary uops.
//! * `mul`/`imul r/m` (1-op)    → 2 IntMul uops (high half+flags, low half)
//! * `rep` string ops           → one dynamic instance per iteration (same PC)
//! * `lock` RMW, `xchg r,m`     → 1 Atomic uop (like a RISC-V AMO)
//!
//! Unified register numbering: RAX..R15 = 0..15, RFLAGS = 16,
//! XMM0..XMM15 = 32..47, x87 registers = 48..55 (renamed stack slots, see
//! [`x87`]), x87 status/control = 56, internal temporaries = 64..71.

mod ckpt;
pub mod decode;
pub mod disasm;
pub mod f80;
mod spec;
mod sse;
mod x87;

use crate::isa::{Frontend, RegValue};
use crate::loader::LoadedImage;
use crate::mem::GuestMemory;
use crate::syscall::{nr, LinuxEnv, SysOutcome};
use crate::types::*;
use decode::{decode, Inst, MemRef, Op, Operand, Seg, SseMov, NO_REG};

/// Returning to this address terminates the program with `eax` as exit code.
pub const EXIT_TRAMPOLINE: u64 = 0xdead_0000;

pub const REG_RFLAGS: ArchReg = 16;
pub const REG_XMM0: ArchReg = 32;
pub const REG_TMP0: ArchReg = 64;
pub const REG_TMP1: ArchReg = 65;
pub const REG_TMP2: ArchReg = 66;

const CF: u64 = 1;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
const DF: u64 = 1 << 10;
const OF: u64 = 1 << 11;
const ARITH_FLAGS: u64 = CF | PF | AF | ZF | SF | OF;
/// Alignment check and ID: user-writable through popf (toggling ID is how
/// programs detect cpuid).
const AC: u64 = 1 << 18;
const ID: u64 = 1 << 21;

const DCACHE_SIZE: usize = 4096;
const MXCSR_RESET: u32 = 0x1f80;
/// CPUID leaf 1 EDX (also AT_HWCAP): FPU TSC CX8 CMOV MMX FXSR SSE SSE2.
pub const CPUID1_EDX: u32 = 0x0780_8111 | (1 << 25) | (1 << 26);
/// CPUID leaf 4 (deterministic cache parameters), subleaf `i`: a fixed
/// description of the default caches (64-byte lines; 32 KiB 8-way L1 data
/// and instruction caches, a 512 KiB 8-way L2 and a 4 MiB 16-way L3, as in
/// the `ooo-medium` preset), each private to one logical processor.
fn cpuid_cache(i: u32) -> (u32, u32, u32, u32) {
    // (type: 1 data, 2 instruction, 3 unified; level; KiB; ways)
    const CACHES: [(u32, u32, u32, u32); 4] = [(1, 1, 32, 8), (2, 1, 32, 8), (3, 2, 512, 8), (3, 3, 4096, 16)];
    match CACHES.get(i as usize) {
        Some(&(ty, level, kib, ways)) => {
            let line = 64;
            let sets = kib * 1024 / (ways * line);
            (ty | level << 5 | 1 << 8, (ways - 1) << 22 | (line - 1), sets - 1, 0)
        }
        None => (0, 0, 0, 0),
    }
}

/// Writable MXCSR bits (DAZ included).
const MXCSR_MASK: u32 = 0xffff;

pub const GPR_NAMES: [&str; 16] =
    ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

#[inline(always)]
fn mask(sz: u8) -> u64 {
    if sz >= 8 {
        u64::MAX
    } else {
        (1u64 << (sz as u32 * 8)) - 1
    }
}
#[inline(always)]
fn sign_bit(sz: u8) -> u64 {
    1u64 << (sz.min(8) as u32 * 8 - 1)
}
#[inline(always)]
fn sext(v: u64, sz: u8) -> i64 {
    match sz {
        1 => v as u8 as i8 as i64,
        2 => v as u16 as i16 as i64,
        4 => v as u32 as i32 as i64,
        _ => v as i64,
    }
}
/// Mask selecting the instruction bytes beyond the first 8 of a `len`-byte instruction.
#[inline(always)]
fn tail_mask(len: u8) -> u64 {
    mask(len.saturating_sub(8))
}
#[inline(always)]
fn parity(v: u64) -> u64 {
    if (v as u8).count_ones().is_multiple_of(2) {
        PF
    } else {
        0
    }
}
#[inline(always)]
fn szp(r: u64, sz: u8) -> u64 {
    let r = r & mask(sz);
    (if r == 0 { ZF } else { 0 }) | (if r & sign_bit(sz) != 0 { SF } else { 0 }) | parity(r)
}

/// Where the memory operand of a cracked instruction sits in the dataflow.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Memory is a source.
    Read,
    /// Memory is the destination only.
    Write,
    /// Memory is read, modified and written back.
    Rmw,
}

/// Micro-op emitter for one macro-instruction.
struct Emit<'a> {
    out: &'a mut Vec<MicroOp>,
    start: usize,
    pc: Addr,
    seq: u64,
    len: u8,
    /// Build micro-ops (false in an untimed run, see
    /// [`Frontend::step_untimed`]: `uop` then hands out one placeholder
    /// slot of `out` again and again, whose contents nothing reads).
    on: bool,
}

impl<'a> Emit<'a> {
    #[inline]
    fn uop(&mut self, class: OpClass, srcs: &[ArchReg], dsts: &[ArchReg]) -> &mut MicroOp {
        if !self.on {
            return self.placeholder();
        }
        let mut u = MicroOp { pc: self.pc, seq: self.seq, class, inst_bytes: self.len, ..Default::default() };
        for &s in srcs {
            u.add_src(s);
        }
        for &d in dsts {
            u.add_dst(d);
        }
        self.out.push(u);
        self.out.last_mut().unwrap()
    }
    #[inline(never)]
    fn placeholder(&mut self) -> &mut MicroOp {
        if self.out.len() == self.start {
            self.out.push(MicroOp::default());
        }
        &mut self.out[self.start]
    }
    #[inline]
    fn finish(self) {
        if !self.on {
            return;
        }
        let n = self.out.len() - self.start;
        for (k, u) in self.out[self.start..].iter_mut().enumerate() {
            u.uop_idx = k as u8;
            u.last_uop = k + 1 == n;
        }
    }
}

#[inline]
fn gpr_id(r: u8) -> ArchReg {
    if r >= 16 {
        (r - 16) as ArchReg
    } else {
        r as ArchReg
    }
}

#[inline]
fn addr_regs(m: &MemRef) -> [ArchReg; 2] {
    let f = |r: u8| if r == NO_REG { REG_NONE } else { r as ArchReg };
    [f(m.base), f(m.index)]
}

/// Register sources of a (non-memory) operand.
#[inline]
fn op_reg(o: &Operand) -> ArchReg {
    match o {
        Operand::Reg(r) => gpr_id(*r),
        Operand::Xmm(x) => REG_XMM0 + *x as ArchReg,
        _ => REG_NONE,
    }
}

/// Mask of flags each condition code reads (for documentation; uops read RFLAGS).
#[inline]
fn cond(flags: u64, cc: u8) -> bool {
    let cf = flags & CF != 0;
    let zf = flags & ZF != 0;
    let sf = flags & SF != 0;
    let of = flags & OF != 0;
    let pf = flags & PF != 0;
    let r = match cc >> 1 {
        0 => of,
        1 => cf,
        2 => zf,
        3 => cf || zf,
        4 => sf,
        5 => pf,
        6 => sf != of,
        _ => zf || (sf != of),
    };
    r ^ (cc & 1 != 0)
}

#[derive(Clone)]
pub struct X86Frontend {
    pub gpr: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub xmm: [u128; 16],
    pub fs_base: u64,
    pub gs_base: u64,
    /// Boxed so that the threads of a process can swap the shared memory
    /// and environment in cheaply (see [`crate::threads`]).
    pub mem: Box<GuestMemory>,
    pub env: Box<LinuxEnv>,
    exit: Option<i64>,
    instret: u64,
    seq: u64,
    dc_tag: Vec<u64>,
    dc_raw: Vec<u64>,
    /// Instruction bytes 8..15 (masked to the instruction length) for long instructions.
    dc_raw2: Vec<u64>,
    dc_inst: Vec<Inst>,
    tsc: u64,
    pub mxcsr: u32,
    /// x87 FPU state.
    pub fpu: x87::X87,
    /// Effective address of the current instruction's explicit memory
    /// operand, computed before any of its register writes.
    cur_ea: u64,
    /// Architectural state saved while a wrong path executes (see `spec.rs`).
    spec_saved: Option<Box<X86Frontend>>,
    /// CPU number reported by `getcpu` (the global hardware thread index).
    hart_id: u64,
}

impl X86Frontend {
    fn blank(mem: GuestMemory, brk: u64) -> Self {
        let nop = Inst {
            op: Op::Nop,
            len: 1,
            size: 0,
            size2: 0,
            dst: Operand::None,
            src: Operand::None,
            src2: Operand::None,
            rep: 0,
            lock: false,
        };
        X86Frontend {
            gpr: [0; 16],
            rip: 0,
            rflags: 0x202,
            xmm: [0; 16],
            fs_base: 0,
            gs_base: 0,
            mem: Box::new(mem),
            env: {
                let mut env = LinuxEnv::new(brk);
                env.set_abi(crate::syscall::Abi::X86_64);
                Box::new(env)
            },
            exit: None,
            instret: 0,
            seq: 0,
            dc_tag: vec![u64::MAX; DCACHE_SIZE],
            dc_raw: vec![0; DCACHE_SIZE],
            dc_raw2: vec![0; DCACHE_SIZE],
            dc_inst: vec![nop; DCACHE_SIZE],
            tsc: 0,
            mxcsr: MXCSR_RESET,
            fpu: x87::X87::default(),
            cur_ea: 0,
            spec_saved: None,
            hart_id: 0,
        }
    }

    /// Create a frontend for a loaded image.
    pub fn new(mut mem: GuestMemory, img: &LoadedImage, args: &[String], envs: &[String]) -> SimResult<Self> {
        let sp = LinuxEnv::setup_stack(&mut mem, img, args, envs);
        let mut fe = Self::blank(mem, img.brk);
        fe.rip = img.entry;
        fe.gpr[4] = sp;
        let entry_is_main = img.symbols.iter().any(|s| s.name == "main" && s.addr == img.entry);
        if entry_is_main {
            fe.gpr[7] = args.len() as u64; // rdi = argc
            fe.gpr[6] = sp + 8; // rsi = argv
            fe.gpr[2] = sp + 16 + 8 * args.len() as u64; // rdx = envp
            fe.push_u64(EXIT_TRAMPOLINE);
        }
        Ok(fe)
    }

    /// Create a frontend running raw code at `base` (for tests and examples).
    /// Returning from the code (`ret`) exits with `eax` as the exit code.
    pub fn from_code(code: &[u8], base: u64) -> Self {
        let mut mem = GuestMemory::new();
        mem.load_segment(base, code, code.len() as u64);
        let brk = (base + code.len() as u64 + 0x1fff) & !0xfff;
        let img = LoadedImage {
            isa: Isa::X86,
            entry: base,
            phdr_addr: 0,
            phnum: 0,
            phentsize: 56,
            brk,
            symbols: Vec::new(),
            text_ranges: vec![(base, base + code.len() as u64)],
            tohost: None,
        };
        let sp = LinuxEnv::setup_stack(&mut mem, &img, &["prog".to_string()], &[]);
        let mut fe = Self::blank(mem, brk);
        fe.rip = base;
        fe.gpr[4] = sp;
        fe.push_u64(EXIT_TRAMPOLINE);
        fe
    }

    pub fn set_echo(&mut self, on: bool) {
        self.env.echo = on;
    }

    pub fn set_stdin(&mut self, data: &[u8]) {
        self.env.stdin = data.to_vec();
    }

    fn push_u64(&mut self, v: u64) {
        self.gpr[4] = self.gpr[4].wrapping_sub(8);
        self.mem.write_u64(self.gpr[4], v);
    }

    // ----- register / operand access -------------------------------------

    #[inline(always)]
    fn get_reg(&self, r: u8, sz: u8) -> u64 {
        if r >= 16 {
            (self.gpr[(r - 16) as usize] >> 8) & 0xff
        } else {
            self.gpr[r as usize] & mask(sz)
        }
    }

    #[inline(always)]
    fn set_reg(&mut self, r: u8, sz: u8, v: u64) {
        if r >= 16 {
            let g = &mut self.gpr[(r - 16) as usize];
            *g = (*g & !0xff00) | ((v & 0xff) << 8);
            return;
        }
        let g = &mut self.gpr[r as usize];
        *g = match sz {
            1 => (*g & !0xff) | (v & 0xff),
            2 => (*g & !0xffff) | (v & 0xffff),
            4 => v & 0xffff_ffff,
            _ => v,
        };
    }

    #[inline(always)]
    fn ea(&self, m: &MemRef) -> u64 {
        let mut a = m.disp as u64;
        if m.base != NO_REG {
            a = a.wrapping_add(self.gpr[m.base as usize]);
        }
        if m.index != NO_REG {
            a = a.wrapping_add(self.gpr[m.index as usize].wrapping_mul(m.scale as u64));
        }
        if m.addr32 {
            a &= 0xffff_ffff;
        }
        match m.seg {
            Seg::None => a,
            Seg::Fs => a.wrapping_add(self.fs_base),
            Seg::Gs => a.wrapping_add(self.gs_base),
        }
    }

    #[inline(always)]
    fn read(&mut self, o: &Operand, sz: u8) -> u64 {
        match o {
            Operand::Reg(r) => self.get_reg(*r, sz),
            Operand::Imm(v) => (*v as u64) & mask(sz),
            Operand::Mem(m) => {
                let a = self.ea(m);
                self.mem.read_sized(a, sz)
            }
            Operand::Xmm(x) => (self.xmm[*x as usize] as u64) & mask(sz),
            Operand::None => 0,
        }
    }

    #[inline(always)]
    fn write(&mut self, o: &Operand, sz: u8, v: u64) {
        match o {
            Operand::Reg(r) => self.set_reg(*r, sz, v),
            Operand::Mem(m) => {
                let a = self.ea(m);
                self.mem.write_sized(a, sz, v)
            }
            _ => {}
        }
    }

    #[inline]
    fn read128(&mut self, o: &Operand) -> u128 {
        match o {
            Operand::Xmm(x) => self.xmm[*x as usize],
            Operand::Mem(m) => {
                let a = self.ea(m);
                let lo = self.mem.read_u64(a) as u128;
                let hi = self.mem.read_u64(a.wrapping_add(8)) as u128;
                lo | (hi << 64)
            }
            Operand::Reg(r) => self.gpr[*r as usize & 15] as u128,
            _ => 0,
        }
    }

    #[inline]
    fn write128(&mut self, o: &Operand, v: u128) {
        match o {
            Operand::Xmm(x) => self.xmm[*x as usize] = v,
            Operand::Mem(m) => {
                let a = self.ea(m);
                self.mem.write_u64(a, v as u64);
                self.mem.write_u64(a.wrapping_add(8), (v >> 64) as u64);
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn set_flags(&mut self, which: u64, val: u64) {
        self.rflags = (self.rflags & !which) | (val & which);
    }

    // ----- flag helpers ---------------------------------------------------

    #[inline(always)]
    fn add_flags(a: u64, b: u64, c: u64, sz: u8) -> (u64, u64) {
        let m = mask(sz);
        let (a, b) = (a & m, b & m);
        let full = a as u128 + b as u128 + c as u128;
        let r = (full as u64) & m;
        let cf = if (full >> (sz as u32 * 8)) & 1 != 0 { CF } else { 0 };
        let of = if (a ^ r) & (b ^ r) & sign_bit(sz) != 0 { OF } else { 0 };
        let af = (a ^ b ^ r) & AF;
        (r, cf | of | af | szp(r, sz))
    }

    #[inline(always)]
    fn sub_flags(a: u64, b: u64, c: u64, sz: u8) -> (u64, u64) {
        let m = mask(sz);
        let (a, b) = (a & m, b & m);
        let r = a.wrapping_sub(b).wrapping_sub(c) & m;
        let cf = if (a as u128) < (b as u128 + c as u128) { CF } else { 0 };
        let of = if (a ^ b) & (a ^ r) & sign_bit(sz) != 0 { OF } else { 0 };
        let af = (a ^ b ^ r) & AF;
        (r, cf | of | af | szp(r, sz))
    }

    #[inline(always)]
    fn alu(&mut self, k: u8, a: u64, b: u64, sz: u8) -> u64 {
        let c = self.rflags & CF;
        let (r, f) = match k {
            0 => Self::add_flags(a, b, 0, sz),
            1 => {
                let r = (a | b) & mask(sz);
                (r, szp(r, sz))
            }
            2 => Self::add_flags(a, b, c, sz),
            3 => Self::sub_flags(a, b, c, sz),
            4 => {
                let r = a & b & mask(sz);
                (r, szp(r, sz))
            }
            5 | 7 => Self::sub_flags(a, b, 0, sz),
            _ => {
                let r = (a ^ b) & mask(sz);
                (r, szp(r, sz))
            }
        };
        self.set_flags(ARITH_FLAGS, f);
        r
    }

    /// One instruction: [`Frontend::step`] with `emit`, and without it the
    /// same execution with no micro-ops built ([`Frontend::step_untimed`]).
    #[inline(always)]
    fn step_impl(&mut self, out: &mut Vec<MicroOp>, emit: bool) -> SimResult<bool> {
        if self.exit.is_some() {
            return Ok(false);
        }
        if self.rip == EXIT_TRAMPOLINE {
            self.exit = Some(self.gpr[0] as i32 as i64);
            return Ok(false);
        }
        let pc = self.rip;
        let inst = match self.fetch_decode() {
            Ok(i) => i,
            Err(err) => {
                self.mem.take_fault();
                return Err(err);
            }
        };
        let mut e = Emit { start: out.len(), out, pc, seq: self.seq, len: inst.len, on: emit };
        if let Err(err) = self.exec(&inst, pc, &mut e) {
            self.rip = pc;
            e.out.truncate(e.start);
            self.mem.take_fault();
            return Err(err);
        }
        if self.mem.has_fault() {
            self.rip = pc;
            e.out.truncate(e.start);
            return Err(self.mem.fault_error(pc));
        }
        e.finish();
        self.instret += 1;
        self.seq += 1;
        Ok(true)
    }

    // ----- decode cache ---------------------------------------------------

    #[inline]
    fn fetch_decode(&mut self) -> SimResult<Inst> {
        let pc = self.rip;
        let slot = (pc as usize ^ (pc >> 12) as usize) & (DCACHE_SIZE - 1);
        let raw = self.mem.read_u64(pc);
        // A thread's cache is allocated at its first miss (see `spawn_thread`).
        if self.dc_tag.get(slot) == Some(&pc) && self.dc_raw[slot] == raw {
            let inst = self.dc_inst[slot];
            if inst.len <= 8 || self.dc_raw2[slot] == self.mem.read_u64(pc + 8) & tail_mask(inst.len) {
                if self.mem.has_fault() {
                    self.forgive_fetch_window(pc, inst.len);
                }
                return Ok(inst);
            }
        }
        if !self.mem.is_mapped(pc) {
            return Err(SimError::MemoryFault { pc, addr: pc });
        }
        let mut buf = [0u8; 16];
        self.mem.read_bytes(pc, &mut buf);
        let inst = decode(&buf, pc)?;
        if self.mem.has_fault() {
            self.forgive_fetch_window(pc, inst.len);
        }
        if self.dc_tag.is_empty() {
            self.dc_tag = vec![u64::MAX; DCACHE_SIZE];
            self.dc_raw = vec![0; DCACHE_SIZE];
            self.dc_raw2 = vec![0; DCACHE_SIZE];
            self.dc_inst = vec![inst; DCACHE_SIZE];
        }
        self.dc_tag[slot] = pc;
        self.dc_raw[slot] = raw;
        self.dc_raw2[slot] = u64::from_le_bytes(buf[8..].try_into().unwrap()) & tail_mask(inst.len);
        self.dc_inst[slot] = inst;
        Ok(inst)
    }

    /// The fetch window (16 bytes) reaches past the last mapped page when an
    /// instruction ends a segment. With strict memory that read records a
    /// fault although the instruction's own bytes are all mapped: drop it
    /// then (no fault is pending when an instruction is fetched).
    #[cold]
    #[inline(never)]
    fn forgive_fetch_window(&mut self, pc: u64, len: u8) {
        let last = pc.wrapping_add(len.max(1) as u64 - 1);
        if self.mem.is_mapped(last) || self.mem.in_region(last) {
            self.mem.take_fault();
        }
    }

    // ----- uop cracking ---------------------------------------------------

    /// Emit the uops for an operation whose (single) memory operand `m`
    /// plays `role`. `srcs`/`dsts` are the register sources/destinations of
    /// the compute part (excluding the memory operand).
    #[allow(clippy::too_many_arguments)]
    fn crack(
        e: &mut Emit,
        class: OpClass,
        role: Role,
        m: Option<(&MemRef, u64, u8)>,
        srcs: &[ArchReg],
        dsts: &[ArchReg],
    ) {
        let (mr, addr, size) = match m {
            None => {
                e.uop(class, srcs, dsts);
                return;
            }
            Some(x) => x,
        };
        let ar = addr_regs(mr);
        let mi = Some(MemInfo { addr, size });
        match role {
            Role::Read => {
                if class == OpClass::Load {
                    let mut all = [REG_NONE; 5];
                    all[..2].copy_from_slice(&ar);
                    for (k, s) in srcs.iter().take(3).enumerate() {
                        all[2 + k] = *s;
                    }
                    let u = e.uop(OpClass::Load, &all, dsts);
                    u.mem = mi;
                } else {
                    let u = e.uop(OpClass::Load, &ar, &[REG_TMP0]);
                    u.mem = mi;
                    let mut s2 = [REG_TMP0, REG_NONE, REG_NONE, REG_NONE];
                    for (k, s) in srcs.iter().take(3).enumerate() {
                        s2[1 + k] = *s;
                    }
                    e.uop(class, &s2, dsts);
                }
            }
            Role::Write => {
                if class == OpClass::Store {
                    let mut all = [REG_NONE; 5];
                    all[..2].copy_from_slice(&ar);
                    for (k, s) in srcs.iter().take(3).enumerate() {
                        all[2 + k] = *s;
                    }
                    let u = e.uop(OpClass::Store, &all, dsts);
                    u.mem = mi;
                } else {
                    let mut d2 = [REG_TMP0, REG_NONE];
                    if let Some(d) = dsts.first() {
                        d2[1] = *d;
                    }
                    e.uop(class, srcs, &d2);
                    let u = e.uop(OpClass::Store, &[ar[0], ar[1], REG_TMP0], &[]);
                    u.mem = mi;
                }
            }
            Role::Rmw => {
                let u = e.uop(OpClass::Load, &ar, &[REG_TMP0]);
                u.mem = mi;
                let mut s2 = [REG_TMP0, REG_NONE, REG_NONE];
                for (k, s) in srcs.iter().take(2).enumerate() {
                    s2[1 + k] = *s;
                }
                let mut d2 = [REG_TMP0, REG_NONE];
                if let Some(d) = dsts.iter().find(|&&d| d != REG_NONE) {
                    d2[1] = *d;
                }
                e.uop(class, &s2, &d2);
                let u = e.uop(OpClass::Store, &[ar[0], ar[1], REG_TMP0], &[]);
                u.mem = mi;
            }
        }
    }

    /// Address registers of `m`. When base and index together would leave
    /// fewer than `room` of a uop's three source slots, an extra uop first
    /// folds them into a temporary.
    fn fit_addr(e: &mut Emit, m: &MemRef, room: usize) -> [ArchReg; 2] {
        let ar = addr_regs(m);
        let n = ar.iter().filter(|&&r| r != REG_NONE).count();
        if n + room <= 3 {
            return ar;
        }
        e.uop(OpClass::IntAlu, &ar, &[REG_TMP2]);
        [REG_TMP2, REG_NONE]
    }

    /// Emit a locked read-modify-write of `m` as one Atomic uop. The address
    /// registers come first, folded if needed so that all sources fit.
    fn atomic(e: &mut Emit, m: &MemRef, addr: u64, size: u8, srcs: &[ArchReg], dsts: &[ArchReg]) {
        let room = srcs.iter().filter(|&&r| r != REG_NONE).count();
        let ar = Self::fit_addr(e, m, room);
        let mut all = [ar[0], ar[1], REG_NONE, REG_NONE, REG_NONE];
        for (k, s) in srcs.iter().take(3).enumerate() {
            all[2 + k] = *s;
        }
        let u = e.uop(OpClass::Atomic, &all, dsts);
        u.mem = Some(MemInfo { addr, size });
    }

    /// Memory operand info for the uops. The address is the one computed
    /// before the instruction executed (`cur_ea`): by the time the uops are
    /// emitted the destination register may already hold its new value, and
    /// it can be one of the address registers (`mov rax, [rax]`).
    #[inline]
    fn mem_of(&self, o: &Operand, size: u8) -> Option<(MemRef, u64, u8)> {
        o.mem().map(|m| (*m, self.cur_ea, size))
    }

    // ----- syscalls --------------------------------------------------------

    fn do_syscall(&mut self) -> SimResult<()> {
        let n = self.gpr[0];
        let a = [self.gpr[7], self.gpr[6], self.gpr[2], self.gpr[10], self.gpr[8], self.gpr[9]];
        let generic = match n {
            0 => nr::READ,
            1 => nr::WRITE,
            3 => nr::CLOSE,
            5 => nr::FSTAT,
            8 => nr::LSEEK,
            9 => nr::MMAP,
            10 => nr::MPROTECT,
            11 => nr::MUNMAP,
            12 => nr::BRK,
            13 => nr::RT_SIGACTION,
            14 => nr::RT_SIGPROCMASK,
            127 => nr::RT_SIGPENDING,
            16 => nr::IOCTL,
            19 => nr::READV,
            20 => nr::WRITEV,
            24 => nr::SCHED_YIELD,
            25 => nr::MREMAP,
            28 => nr::MADVISE,
            32 => nr::DUP,
            35 => nr::NANOSLEEP,
            39 => nr::GETPID,
            60 => nr::EXIT,
            62 => nr::KILL,
            72 => nr::FCNTL,
            79 => nr::GETCWD,
            96 => nr::GETTIMEOFDAY,
            97 => nr::GETRLIMIT,
            99 => nr::SYSINFO,
            100 => nr::TIMES,
            102 => nr::GETUID,
            104 => nr::GETGID,
            107 => nr::GETEUID,
            108 => nr::GETEGID,
            110 => nr::GETPPID,
            186 => nr::GETTID,
            200 => nr::TKILL,
            202 => nr::FUTEX,
            204 => nr::SCHED_GETAFFINITY,
            203 => nr::SCHED_SETAFFINITY,
            142 => nr::SCHED_SETPARAM,
            143 => nr::SCHED_GETPARAM,
            144 => nr::SCHED_SETSCHEDULER,
            145 => nr::SCHED_GETSCHEDULER,
            146 => nr::SCHED_GET_PRIORITY_MAX,
            147 => nr::SCHED_GET_PRIORITY_MIN,
            309 => nr::GETCPU,
            324 => nr::MEMBARRIER,
            334 => nr::RSEQ,
            218 => nr::SET_TID_ADDRESS,
            228 => nr::CLOCK_GETTIME,
            229 => nr::CLOCK_GETRES,
            230 => nr::CLOCK_NANOSLEEP,
            231 => nr::EXIT_GROUP,
            234 => nr::TGKILL,
            257 => nr::OPENAT,
            262 => nr::NEWFSTATAT,
            273 => nr::SET_ROBUST_LIST,
            292 => nr::DUP3,
            302 => nr::PRLIMIT64,
            318 => nr::GETRANDOM,
            332 => nr::STATX,
            nr::SIMPIPE_ROI => nr::SIMPIPE_ROI,
            // The device interface of heterogeneous mode: the same numbers
            // and arguments on both ISAs.
            crate::hetero::nr::FIRST..=crate::hetero::nr::LAST => n,
            // Custom units (`crate::ext`): the same number on both ISAs.
            crate::ext::SIMPIPE_CX => n,
            267 | 89 => nr::READLINKAT,
            17 => nr::PREAD64,
            56 => nr::CLONE,
            435 => nr::CLONE3,
            80 => nr::CHDIR,
            217 => nr::GETDENTS64,
            269 | 439 => nr::FACCESSAT,
            // Path-based legacy calls: the *at forms relative to the cwd.
            2 => nr::OPENAT,
            4 | 6 => nr::NEWFSTATAT,
            21 => nr::FACCESSAT,
            // dup2: dup3 that allows equal descriptors.
            33 => nr::DUP3,
            // Writable files: the *at forms and the legacy path-based calls.
            18 => nr::PWRITE64,
            74 => nr::FSYNC,
            75 => nr::FDATASYNC,
            76 => nr::TRUNCATE,
            77 => nr::FTRUNCATE,
            91 => nr::FCHMOD,
            95 => nr::UMASK,
            162 => nr::SYNC,
            258 | 83 => nr::MKDIRAT,
            263 | 84 | 87 => nr::UNLINKAT,
            264 | 316 | 82 => nr::RENAMEAT2,
            268 | 90 => nr::FCHMODAT,
            295 => nr::PREADV,
            296 => nr::PWRITEV,
            85 => nr::OPENAT,
            // Handled locally below.
            158 | 63 | 201 => u64::MAX,
            _ => u64::MAX - 1,
        };
        const AT_FDCWD: u64 = -100i64 as u64;
        let a = match n {
            2 | 4 | 6 | 21 | 89 => [AT_FDCWD, a[0], a[1], a[2], 0, 0],
            33 => [a[0], a[1], u64::MAX, 0, 0, 0],
            // mkdir(path, mode), chmod(path, mode), unlink(path), rmdir(path)
            // (unlinkat with AT_REMOVEDIR), creat(path, mode) (open with
            // O_WRONLY | O_CREAT | O_TRUNC), rename(old, new), and renameat,
            // which is renameat2 without flags.
            83 | 90 => [AT_FDCWD, a[0], a[1], 0, 0, 0],
            87 => [AT_FDCWD, a[0], 0, 0, 0, 0],
            84 => [AT_FDCWD, a[0], 0x200, 0, 0, 0],
            85 => [AT_FDCWD, a[0], 0o1101, a[1], 0, 0],
            82 => [AT_FDCWD, a[0], AT_FDCWD, a[1], 0, 0],
            264 => [a[0], a[1], a[2], a[3], 0, 0],
            _ => a,
        };
        let ret: i64 = if generic == u64::MAX {
            match n {
                158 => match a[0] {
                    0x1001 => {
                        self.gs_base = a[1];
                        0
                    }
                    0x1002 => {
                        self.fs_base = a[1];
                        0
                    }
                    0x1003 => {
                        self.mem.write_u64(a[1], self.fs_base);
                        0
                    }
                    0x1004 => {
                        self.mem.write_u64(a[1], self.gs_base);
                        0
                    }
                    _ => -22,
                },
                63 => {
                    let r = self.env.syscall(nr::UNAME, a, &mut self.mem, self.instret);
                    let mut b = [0u8; 65];
                    b[..6].copy_from_slice(b"x86_64");
                    self.mem.write_bytes(a[0].wrapping_add(4 * 65), &b);
                    match r {
                        SysOutcome::Ret(v) => v,
                        SysOutcome::Exit(_) => 0,
                    }
                }
                201 => {
                    let t = (self.env.now_ns(self.instret) / 1_000_000_000) as i64;
                    if a[0] != 0 {
                        self.mem.write_u64(a[0], t as u64);
                    }
                    t
                }
                _ => unreachable!(),
            }
        } else if generic == u64::MAX - 1 {
            self.env.note_unknown(n);
            -38 // ENOSYS
        } else {
            let r = match self.env.syscall(generic, a, &mut self.mem, self.instret) {
                SysOutcome::Ret(v) => v,
                SysOutcome::Exit(code) => {
                    self.exit = Some(code);
                    0
                }
            };
            if generic == nr::GETCPU {
                crate::isa::report_cpu(&self.env, &mut self.mem, a[0], self.hart_id);
            }
            r
        };
        self.gpr[0] = ret as u64;
        if let Some(what) = self.env.take_strict_error() {
            return Err(SimError::Unsupported { pc: self.rip, what });
        }
        if let Some(e) = self.env.take_unit_error(self.rip) {
            return Err(e);
        }
        Ok(())
    }

    /// Write MXCSR (reserved bits already checked). Every mode is modelled:
    /// rounding control, exception masks, flush-to-zero and DAZ.
    fn set_mxcsr(&mut self, v: u32, _pc: u64) -> SimResult<()> {
        self.mxcsr = v;
        Ok(())
    }

    /// Record the SSE exception flags an instruction raised; an unmasked one
    /// is a SIMD floating-point exception (#XM), which stops the simulation.
    fn sse_flags(&mut self, flags: u16, pc: u64) -> SimResult<()> {
        let unmasked = flags as u32 & !(self.mxcsr >> 7) & 0x3f;
        if unmasked != 0 {
            return Err(SimError::Other(format!(
                "x86 SIMD floating-point exception (#XM, MXCSR flags {unmasked:#x}) at pc 0x{pc:x}; signal delivery is not modelled"
            )));
        }
        self.mxcsr |= flags as u32 & 0x3f;
        Ok(())
    }

    // ----- execution --------------------------------------------------------

    fn exec(&mut self, i: &Inst, pc: u64, e: &mut Emit) -> SimResult<()> {
        let next = pc.wrapping_add(i.len as u64);
        self.rip = next;
        if let Some(m) = i.dst.mem().or(i.src.mem()).or(i.src2.mem()) {
            self.cur_ea = self.ea(m);
            if self.cur_ea & 15 != 0 && decode::needs_m128_alignment(i.op) {
                return Err(SimError::Other(format!(
                    "x86 #GP: misaligned 16-byte SSE operand 0x{:x} at pc 0x{pc:x}",
                    self.cur_ea
                )));
            }
        }
        let sz = i.size;
        use OpClass::*;
        match i.op {
            Op::Nop => {
                e.uop(Nop, &[], &[]);
            }
            Op::Mov => {
                let v = self.read(&i.src, if i.size2 != 0 { i.size2 } else { sz });
                self.write(&i.dst, sz, v);
                // An 8/16-bit register write merges into the old register value.
                let merge = if sz < 4 { op_reg(&i.dst) } else { REG_NONE };
                if let Some((m, a, s)) = self.mem_of(&i.src, sz) {
                    Self::crack(e, Load, Role::Read, Some((&m, a, s)), &[merge], &[op_reg(&i.dst)]);
                } else if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    Self::crack(e, Store, Role::Write, Some((&m, a, s)), &[op_reg(&i.src)], &[]);
                } else {
                    e.uop(IntAlu, &[op_reg(&i.src), merge], &[op_reg(&i.dst)]);
                }
            }
            Op::Movzx | Op::Movsx => {
                let v = self.read(&i.src, i.size2);
                let v = if i.op == Op::Movsx { sext(v, i.size2) as u64 } else { v };
                self.write(&i.dst, sz, v);
                let merge = if sz < 4 { op_reg(&i.dst) } else { REG_NONE };
                if let Some((m, a, s)) = self.mem_of(&i.src, i.size2) {
                    Self::crack(e, Load, Role::Read, Some((&m, a, s)), &[merge], &[op_reg(&i.dst)]);
                } else {
                    e.uop(IntAlu, &[op_reg(&i.src), merge], &[op_reg(&i.dst)]);
                }
            }
            Op::Lea => {
                let m = *i.src.mem().unwrap();
                let mut a = m.disp as u64;
                if m.base != NO_REG {
                    a = a.wrapping_add(self.gpr[m.base as usize]);
                }
                if m.index != NO_REG {
                    a = a.wrapping_add(self.gpr[m.index as usize].wrapping_mul(m.scale as u64));
                }
                if m.addr32 {
                    a &= 0xffff_ffff;
                }
                self.write(&i.dst, sz, a);
                let ar = addr_regs(&m);
                let merge = if sz < 4 { op_reg(&i.dst) } else { REG_NONE };
                e.uop(IntAlu, &[ar[0], ar[1], merge], &[op_reg(&i.dst)]);
            }
            Op::Alu(k) => {
                let a = self.read(&i.dst, sz);
                let b = self.read(&i.src, sz);
                let r = self.alu(k, a, b, sz);
                if k != 7 {
                    self.write(&i.dst, sz, r);
                }
                let rf = if k == 2 || k == 3 { REG_RFLAGS } else { REG_NONE };
                // xor/sub reg,reg is a dependency-breaking zero idiom; an 8/16-bit
                // form still merges into the rest of the register.
                let zero_idiom = (k == 6 || k == 5) && i.dst == i.src && !i.dst.is_mem() && sz >= 4;
                if let (true, Some((m, a, s))) = (i.lock, self.mem_of(&i.dst, sz)) {
                    Self::atomic(e, &m, a, s, &[op_reg(&i.src), rf], &[REG_RFLAGS]);
                } else if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    let role = if k == 7 { Role::Read } else { Role::Rmw };
                    Self::crack(e, IntAlu, role, Some((&m, a, s)), &[op_reg(&i.src), rf], &[REG_RFLAGS]);
                } else if let Some((m, a, s)) = self.mem_of(&i.src, sz) {
                    let d = if k == 7 { REG_NONE } else { op_reg(&i.dst) };
                    Self::crack(e, IntAlu, Role::Read, Some((&m, a, s)), &[op_reg(&i.dst), rf], &[d, REG_RFLAGS]);
                } else if zero_idiom {
                    e.uop(IntAlu, &[], &[op_reg(&i.dst), REG_RFLAGS]);
                } else {
                    let d = if k == 7 { REG_NONE } else { op_reg(&i.dst) };
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src), rf], &[d, REG_RFLAGS]);
                }
            }
            Op::Test => {
                let a = self.read(&i.dst, sz);
                let b = self.read(&i.src, sz);
                let r = a & b & mask(sz);
                self.set_flags(ARITH_FLAGS, szp(r, sz));
                if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    Self::crack(e, IntAlu, Role::Read, Some((&m, a, s)), &[op_reg(&i.src)], &[REG_RFLAGS]);
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src)], &[REG_RFLAGS]);
                }
            }
            Op::Inc | Op::Dec | Op::Neg | Op::Not => {
                let a = self.read(&i.dst, sz);
                let r = match i.op {
                    Op::Inc => {
                        let (r, f) = Self::add_flags(a, 1, 0, sz);
                        self.set_flags(ARITH_FLAGS & !CF, f);
                        r
                    }
                    Op::Dec => {
                        let (r, f) = Self::sub_flags(a, 1, 0, sz);
                        self.set_flags(ARITH_FLAGS & !CF, f);
                        r
                    }
                    Op::Neg => {
                        let (r, f) = Self::sub_flags(0, a, 0, sz);
                        self.set_flags(ARITH_FLAGS, f);
                        r
                    }
                    _ => !a & mask(sz),
                };
                self.write(&i.dst, sz, r);
                let fl = if i.op == Op::Not { REG_NONE } else { REG_RFLAGS };
                // inc/dec preserve CF architecturally, but like modern cores
                // (flag renaming in groups) they do not wait for the previous
                // flags producer: no RFLAGS source in the dependency model.
                if let (true, Some((m, a, s))) = (i.lock, self.mem_of(&i.dst, sz)) {
                    Self::atomic(e, &m, a, s, &[], &[fl]);
                } else if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    Self::crack(e, IntAlu, Role::Rmw, Some((&m, a, s)), &[], &[fl]);
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst)], &[op_reg(&i.dst), fl]);
                }
            }
            Op::Mul | Op::Imul1 => {
                let b = self.read(&i.src, sz);
                let a = self.get_reg(0, sz);
                let bits = sz as u32 * 8;
                let (lo, hi, ovf) = if i.op == Op::Mul {
                    let p = (a as u128) * (b as u128);
                    let lo = (p as u64) & mask(sz);
                    let hi = ((p >> bits) as u64) & mask(sz);
                    (lo, hi, hi != 0)
                } else {
                    let p = (sext(a, sz) as i128) * (sext(b, sz) as i128);
                    let lo = (p as u64) & mask(sz);
                    let hi = ((p >> bits) as u64) & mask(sz);
                    (lo, hi, p != sext(lo, sz) as i128)
                };
                if sz == 1 {
                    self.set_reg(0, 2, lo | (hi << 8));
                } else {
                    self.set_reg(0, sz, lo);
                    self.set_reg(2, sz, hi);
                }
                let f = if ovf { CF | OF } else { 0 };
                self.set_flags(ARITH_FLAGS, f | szp(lo, sz));
                let src = if let Some((m, a, s)) = self.mem_of(&i.src, sz) {
                    let u = e.uop(Load, &addr_regs(&m), &[REG_TMP0]);
                    u.mem = Some(MemInfo { addr: a, size: s });
                    REG_TMP0
                } else {
                    op_reg(&i.src)
                };
                if sz == 1 {
                    e.uop(IntMul, &[0, src], &[0, REG_RFLAGS]);
                } else {
                    // A 16-bit result merges into rdx.
                    let merge = if sz == 2 { 2 } else { REG_NONE };
                    e.uop(IntMul, &[0, src, merge], &[2, REG_RFLAGS]);
                    e.uop(IntMul, &[0, src], &[0]);
                }
            }
            Op::Imul => {
                let a = self.read(&i.src, sz);
                let b = self.read(&i.src2, sz);
                let p = (sext(a, sz) as i128) * (sext(b, sz) as i128);
                let lo = (p as u64) & mask(sz);
                let f = if p != sext(lo, sz) as i128 { CF | OF } else { 0 };
                self.set_flags(ARITH_FLAGS, f | szp(lo, sz));
                self.write(&i.dst, sz, lo);
                let memop = if i.src.is_mem() { &i.src } else { &i.src2 };
                let other = if i.src.is_mem() { &i.src2 } else { &i.src };
                let merge = if sz < 4 { op_reg(&i.dst) } else { REG_NONE };
                if let Some((m, a, s)) = self.mem_of(memop, sz) {
                    Self::crack(
                        e,
                        IntMul,
                        Role::Read,
                        Some((&m, a, s)),
                        &[op_reg(other), merge],
                        &[op_reg(&i.dst), REG_RFLAGS],
                    );
                } else {
                    e.uop(IntMul, &[op_reg(&i.src), op_reg(&i.src2), merge], &[op_reg(&i.dst), REG_RFLAGS]);
                }
            }
            Op::Div | Op::Idiv => {
                let d = self.read(&i.src, sz);
                let bits = sz as u32 * 8;
                let (num_lo, num_hi) = if sz == 1 {
                    (self.get_reg(0, 2) & 0xff, (self.get_reg(0, 2) >> 8) & 0xff)
                } else {
                    (self.get_reg(0, sz), self.get_reg(2, sz))
                };
                if d == 0 {
                    return Err(SimError::Other(format!("x86 #DE: divide by zero at pc 0x{pc:x}")));
                }
                let (q, r) = if i.op == Op::Div {
                    let n = ((num_hi as u128) << bits) | num_lo as u128;
                    let q = n / d as u128;
                    if q > mask(sz) as u128 {
                        return Err(SimError::Other(format!("x86 #DE: quotient overflow at pc 0x{pc:x}")));
                    }
                    (q as u64, (n % d as u128) as u64)
                } else {
                    let n = (((num_hi as u128) << bits) | num_lo as u128) as i128;
                    let n = (n << (128 - 2 * bits)) >> (128 - 2 * bits);
                    let dv = sext(d, sz) as i128;
                    // i128::MIN / -1 (64-bit operands) overflows i128 itself.
                    let q = n.checked_div(dv).unwrap_or(i128::MAX);
                    let lim = 1i128 << (bits - 1);
                    if q >= lim || q < -lim {
                        return Err(SimError::Other(format!("x86 #DE: quotient overflow at pc 0x{pc:x}")));
                    }
                    (q as u64 & mask(sz), (n % dv) as u64 & mask(sz))
                };
                if sz == 1 {
                    self.set_reg(0, 2, (q & 0xff) | ((r & 0xff) << 8));
                } else {
                    self.set_reg(0, sz, q);
                    self.set_reg(2, sz, r);
                }
                let src = if let Some((m, a, s)) = self.mem_of(&i.src, sz) {
                    let u = e.uop(Load, &addr_regs(&m), &[REG_TMP0]);
                    u.mem = Some(MemInfo { addr: a, size: s });
                    REG_TMP0
                } else {
                    op_reg(&i.src)
                };
                if sz == 1 {
                    e.uop(IntDiv, &[0, src], &[0]);
                } else {
                    e.uop(IntDiv, &[0, 2, src], &[0, 2]);
                }
            }
            Op::Shift(k) => {
                let a = self.read(&i.dst, sz);
                let cmask = if sz == 8 { 63 } else { 31 };
                let cnt = (self.read(&i.src, 1) & cmask) as u32;
                let bits = sz as u32 * 8;
                let mut r = a;
                if cnt != 0 {
                    let mut f = self.rflags;
                    let sb = sign_bit(sz);
                    match k {
                        0 | 1 => {
                            let c = cnt % bits;
                            r = if c == 0 {
                                a
                            } else if k == 0 {
                                ((a << c) | (a >> (bits - c))) & mask(sz)
                            } else {
                                ((a >> c) | (a << (bits - c))) & mask(sz)
                            };
                            let cf = if k == 0 { r & 1 } else { (r & sb != 0) as u64 };
                            f = (f & !CF) | cf;
                            let of = if k == 0 {
                                ((r & sb != 0) as u64) ^ cf
                            } else {
                                ((r & sb != 0) as u64) ^ ((r & (sb >> 1) != 0) as u64)
                            };
                            f = (f & !OF) | if of != 0 { OF } else { 0 };
                        }
                        2 | 3 => {
                            let c = cnt % (bits + 1);
                            let mut cf = f & CF;
                            for _ in 0..c {
                                if k == 2 {
                                    let out = (r & sb != 0) as u64;
                                    r = ((r << 1) | cf) & mask(sz);
                                    cf = out;
                                } else {
                                    let out = r & 1;
                                    r = (r >> 1) | if cf != 0 { sb } else { 0 };
                                    cf = out;
                                }
                            }
                            let of = if k == 2 {
                                ((r & sb != 0) as u64) ^ cf
                            } else {
                                ((r & sb != 0) as u64) ^ ((r & (sb >> 1) != 0) as u64)
                            };
                            f = (f & !(CF | OF)) | cf | if of != 0 { OF } else { 0 };
                        }
                        4 | 6 => {
                            let wide = (a as u128) << cnt;
                            r = (wide as u64) & mask(sz);
                            let cf = ((wide >> bits) & 1) as u64;
                            let of = ((r & sb != 0) as u64) ^ cf;
                            f = (f & !ARITH_FLAGS) | cf | if of != 0 { OF } else { 0 } | szp(r, sz);
                        }
                        5 => {
                            r = if cnt >= bits { 0 } else { a >> cnt };
                            let cf = if cnt > bits { 0 } else { (a >> (cnt - 1)) & 1 };
                            let of = if a & sb != 0 { OF } else { 0 };
                            f = (f & !ARITH_FLAGS) | cf | of | szp(r, sz);
                        }
                        _ => {
                            let s = sext(a, sz);
                            r = (s >> cnt.min(63)) as u64 & mask(sz);
                            let cf = ((s >> (cnt - 1).min(63)) & 1) as u64;
                            f = (f & !ARITH_FLAGS) | cf | szp(r, sz);
                        }
                    }
                    self.rflags = f;
                    self.write(&i.dst, sz, r);
                } else if sz == 4 && !i.dst.is_mem() {
                    // A 32-bit result is zero-extended even when the count is 0.
                    self.write(&i.dst, 4, a);
                }
                let cnt_reg = op_reg(&i.src);
                // Flags are read by rcl/rcr and kept when the count is 0 (always
                // possible with cl, known at decode for an immediate).
                let rf_src = if matches!(i.src, Operand::Reg(_)) || k == 2 || k == 3 || cnt == 0 {
                    REG_RFLAGS
                } else {
                    REG_NONE
                };
                if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    Self::crack(e, IntAlu, Role::Rmw, Some((&m, a, s)), &[cnt_reg, rf_src], &[REG_RFLAGS]);
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst), cnt_reg, rf_src], &[op_reg(&i.dst), REG_RFLAGS]);
                }
            }
            Op::Shld | Op::Shrd => {
                let a = self.read(&i.dst, sz);
                let b = self.read(&i.src, sz);
                let cmask = if sz == 8 { 63 } else { 31 };
                let cnt = (self.read(&i.src2, 1) & cmask) as u32;
                let bits = sz as u32 * 8;
                if cnt != 0 && cnt <= bits {
                    let (r, cf) = if i.op == Op::Shld {
                        let wide = ((a as u128) << bits) | b as u128;
                        let r = ((wide << cnt) >> bits) as u64 & mask(sz);
                        (r, (a >> (bits - cnt)) & 1)
                    } else {
                        let wide = ((b as u128) << bits) | a as u128;
                        let r = (wide >> cnt) as u64 & mask(sz);
                        (r, (a >> (cnt - 1)) & 1)
                    };
                    let of = if (r ^ a) & sign_bit(sz) != 0 { OF } else { 0 };
                    self.rflags = (self.rflags & !ARITH_FLAGS) | cf | of | szp(r, sz);
                    self.write(&i.dst, sz, r);
                } else if cnt == 0 && sz == 4 && !i.dst.is_mem() {
                    self.write(&i.dst, 4, a);
                }
                if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    Self::crack(
                        e,
                        IntAlu,
                        Role::Rmw,
                        Some((&m, a, s)),
                        &[op_reg(&i.src), op_reg(&i.src2)],
                        &[REG_RFLAGS],
                    );
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src), op_reg(&i.src2)], &[op_reg(&i.dst), REG_RFLAGS]);
                }
            }
            Op::Bt(k) => {
                let bits = sz as u64 * 8;
                let off = self.read(&i.src, sz);
                // Memory form with register offset addresses the bit string.
                let (dst, bit) = match (&i.dst, &i.src) {
                    (Operand::Mem(m), Operand::Reg(_)) => {
                        let so = sext(off, sz);
                        let mut m2 = *m;
                        m2.disp = m2.disp.wrapping_add(so.div_euclid(bits as i64) * sz as i64);
                        (Operand::Mem(m2), so.rem_euclid(bits as i64) as u64)
                    }
                    _ => (i.dst, off % bits),
                };
                if let Some(m) = dst.mem() {
                    self.cur_ea = self.ea(m);
                }
                let v = self.read(&dst, sz);
                let cf = (v >> bit) & 1;
                self.set_flags(CF, cf);
                let nv = match k {
                    1 => v | (1 << bit),
                    2 => v & !(1 << bit),
                    3 => v ^ (1 << bit),
                    _ => v,
                };
                if k != 0 {
                    self.write(&dst, sz, nv);
                }
                // With a register bit offset the address also depends on that register.
                let dst = match (dst, &i.src) {
                    (Operand::Mem(mut m), Operand::Reg(r)) if m.index == NO_REG => {
                        m.index = *r;
                        Operand::Mem(m)
                    }
                    (d, _) => d,
                };
                if let (true, Some((m, a, s))) = (i.lock, self.mem_of(&dst, sz)) {
                    Self::atomic(e, &m, a, s, &[op_reg(&i.src)], &[REG_RFLAGS]);
                } else if let Some((m, a, s)) = self.mem_of(&dst, sz) {
                    let role = if k == 0 { Role::Read } else { Role::Rmw };
                    Self::crack(e, IntAlu, role, Some((&m, a, s)), &[op_reg(&i.src)], &[REG_RFLAGS]);
                } else {
                    let d = if k == 0 { REG_NONE } else { op_reg(&i.dst) };
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src)], &[d, REG_RFLAGS]);
                }
            }
            Op::Bsf | Op::Bsr | Op::Tzcnt | Op::Lzcnt | Op::Popcnt => {
                let v = self.read(&i.src, sz);
                let bits = sz as u32 * 8;
                match i.op {
                    Op::Bsf | Op::Bsr => {
                        if v == 0 {
                            // The destination keeps its value, but a 32-bit
                            // write still clears the upper half (as on
                            // hardware and in the Linux kernel's ffs()).
                            if sz == 4 {
                                let old = self.read(&i.dst, 4);
                                self.write(&i.dst, 4, old);
                            }
                            self.set_flags(ZF, ZF);
                        } else {
                            let r = if i.op == Op::Bsf { v.trailing_zeros() } else { 63 - v.leading_zeros() };
                            self.write(&i.dst, sz, r as u64);
                            self.set_flags(ZF, 0);
                        }
                    }
                    Op::Tzcnt | Op::Lzcnt => {
                        let r = if v == 0 {
                            bits
                        } else if i.op == Op::Tzcnt {
                            v.trailing_zeros()
                        } else {
                            v.leading_zeros() - (64 - bits)
                        };
                        self.write(&i.dst, sz, r as u64);
                        self.set_flags(CF | ZF, (if v == 0 { CF } else { 0 }) | (if r == 0 { ZF } else { 0 }));
                    }
                    _ => {
                        let r = v.count_ones() as u64;
                        self.write(&i.dst, sz, r);
                        self.set_flags(ARITH_FLAGS, if v == 0 { ZF } else { 0 });
                    }
                }
                // bsf/bsr keep the destination for a zero source; 16-bit forms merge.
                let keep = if matches!(i.op, Op::Bsf | Op::Bsr) || sz < 4 { op_reg(&i.dst) } else { REG_NONE };
                if let Some((m, a, s)) = self.mem_of(&i.src, sz) {
                    Self::crack(e, IntAlu, Role::Read, Some((&m, a, s)), &[keep], &[op_reg(&i.dst), REG_RFLAGS]);
                } else {
                    e.uop(IntAlu, &[op_reg(&i.src), keep], &[op_reg(&i.dst), REG_RFLAGS]);
                }
            }
            Op::Bswap => {
                let v = self.read(&i.dst, sz);
                let r = if sz == 8 { v.swap_bytes() } else { (v as u32).swap_bytes() as u64 };
                self.write(&i.dst, sz, r);
                e.uop(IntAlu, &[op_reg(&i.dst)], &[op_reg(&i.dst)]);
            }
            Op::Xchg => {
                let a = self.read(&i.dst, sz);
                let b = self.read(&i.src, sz);
                self.write(&i.dst, sz, b);
                self.write(&i.src, sz, a);
                if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    let ar = addr_regs(&m);
                    let u = e.uop(Atomic, &[ar[0], ar[1], op_reg(&i.src)], &[op_reg(&i.src)]);
                    u.mem = Some(MemInfo { addr: a, size: s });
                    u.serialize = false;
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src)], &[op_reg(&i.dst), op_reg(&i.src)]);
                }
            }
            Op::Cmpxchg => {
                let d = self.read(&i.dst, sz);
                let acc = self.get_reg(0, sz);
                let (_, f) = Self::sub_flags(acc, d, 0, sz);
                self.set_flags(ARITH_FLAGS, f);
                if acc == d {
                    let s = self.read(&i.src, sz);
                    self.write(&i.dst, sz, s);
                } else {
                    if i.dst.is_mem() {
                        // The destination is always written (locked RMW).
                        self.write(&i.dst, sz, d);
                    }
                    self.set_reg(0, sz, d);
                }
                if let Some((m, a, s)) = self.mem_of(&i.dst, sz) {
                    // The locked compare reads the accumulator.
                    Self::atomic(e, &m, a, s, &[op_reg(&i.src), 0], &[REG_TMP0]);
                    e.uop(IntAlu, &[REG_TMP0, 0], &[0, REG_RFLAGS]);
                } else {
                    // flags = acc - dst; dst = ZF ? src : dst; acc = ZF ? acc : dst.
                    let d = op_reg(&i.dst);
                    e.uop(IntAlu, &[0, d], &[REG_RFLAGS]);
                    e.uop(IntAlu, &[d, op_reg(&i.src), REG_RFLAGS], &[d]);
                    e.uop(IntAlu, &[0, d, REG_RFLAGS], &[0]);
                }
            }
            Op::Xadd => {
                let d = self.read(&i.dst, sz);
                let s = self.read(&i.src, sz);
                let (r, f) = Self::add_flags(d, s, 0, sz);
                self.set_flags(ARITH_FLAGS, f);
                if i.dst.is_mem() {
                    // Store before updating the source register: it may be an address register.
                    self.write(&i.dst, sz, r);
                    self.write(&i.src, sz, d);
                } else {
                    // xadd r,r with the same register ends with the sum.
                    self.write(&i.src, sz, d);
                    self.write(&i.dst, sz, r);
                }
                if let Some((m, a, msz)) = self.mem_of(&i.dst, sz) {
                    let ar = addr_regs(&m);
                    let u = e.uop(Atomic, &[ar[0], ar[1], op_reg(&i.src)], &[op_reg(&i.src), REG_RFLAGS]);
                    u.mem = Some(MemInfo { addr: a, size: msz });
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src)], &[op_reg(&i.dst), op_reg(&i.src)]);
                    e.uop(IntAlu, &[op_reg(&i.dst)], &[REG_RFLAGS]);
                }
            }
            Op::Cmov(cc) => {
                let v = self.read(&i.src, sz);
                if cond(self.rflags, cc) {
                    self.write(&i.dst, sz, v);
                } else if sz == 4 {
                    // 32-bit cmov always zero-extends the destination.
                    let d = self.get_reg(
                        match i.dst {
                            Operand::Reg(r) => r,
                            _ => 0,
                        },
                        4,
                    );
                    self.write(&i.dst, 4, d);
                }
                if let Some((m, a, s)) = self.mem_of(&i.src, sz) {
                    Self::crack(
                        e,
                        IntAlu,
                        Role::Read,
                        Some((&m, a, s)),
                        &[op_reg(&i.dst), REG_RFLAGS],
                        &[op_reg(&i.dst)],
                    );
                } else {
                    e.uop(IntAlu, &[op_reg(&i.dst), op_reg(&i.src), REG_RFLAGS], &[op_reg(&i.dst)]);
                }
            }
            Op::Setcc(cc) => {
                let v = cond(self.rflags, cc) as u64;
                self.write(&i.dst, 1, v);
                if let Some((m, a, s)) = self.mem_of(&i.dst, 1) {
                    Self::crack(e, IntAlu, Role::Write, Some((&m, a, s)), &[REG_RFLAGS], &[]);
                } else {
                    e.uop(IntAlu, &[REG_RFLAGS, op_reg(&i.dst)], &[op_reg(&i.dst)]);
                }
            }
            Op::Jcc(_) | Op::Jrcxz => {
                let target = next.wrapping_add(self.read(&i.src, 8));
                let taken = match i.op {
                    Op::Jcc(cc2) => cond(self.rflags, cc2),
                    // jecxz (0x67) tests ECX only.
                    _ if i.size2 == 4 => self.gpr[1] as u32 == 0,
                    _ => self.gpr[1] == 0,
                };
                if taken {
                    self.rip = target;
                }
                let src = if i.op == Op::Jrcxz { 1 } else { REG_RFLAGS };
                let u = e.uop(Branch, &[src], &[]);
                u.branch = Some(BranchInfo { kind: BranchKind::Cond, taken, target });
            }
            Op::Jmp => {
                if let Operand::Imm(off) = i.src {
                    let target = next.wrapping_add(off as u64);
                    self.rip = target;
                    let u = e.uop(Jump, &[], &[]);
                    u.branch = Some(BranchInfo { kind: BranchKind::Direct, taken: true, target });
                } else {
                    let target = self.read(&i.src, 8);
                    self.rip = target;
                    let src = if let Some((m, a, s)) = self.mem_of(&i.src, 8) {
                        let u = e.uop(Load, &addr_regs(&m), &[REG_TMP0]);
                        u.mem = Some(MemInfo { addr: a, size: s });
                        REG_TMP0
                    } else {
                        op_reg(&i.src)
                    };
                    let u = e.uop(Jump, &[src], &[]);
                    u.branch = Some(BranchInfo { kind: BranchKind::Indirect, taken: true, target });
                }
            }
            Op::Call => {
                let (target, kind, src) = if let Operand::Imm(off) = i.src {
                    (next.wrapping_add(off as u64), BranchKind::Call, REG_NONE)
                } else {
                    let t = self.read(&i.src, 8);
                    let src = if let Some((m, a, s)) = self.mem_of(&i.src, 8) {
                        let u = e.uop(Load, &addr_regs(&m), &[REG_TMP0]);
                        u.mem = Some(MemInfo { addr: a, size: s });
                        REG_TMP0
                    } else {
                        op_reg(&i.src)
                    };
                    (t, BranchKind::IndirectCall, src)
                };
                self.push_u64(next);
                let u = e.uop(Store, &[], &[]);
                u.mem = Some(MemInfo { addr: self.gpr[4], size: 8 });
                let u = e.uop(Jump, &[src], &[]);
                u.branch = Some(BranchInfo { kind, taken: true, target });
                self.rip = target;
            }
            Op::Ret => {
                let sp = self.gpr[4];
                let target = self.mem.read_u64(sp);
                let extra = self.read(&i.src, 8);
                self.gpr[4] = sp.wrapping_add(8).wrapping_add(extra);
                self.rip = target;
                let u = e.uop(Load, &[], &[REG_TMP0]);
                u.mem = Some(MemInfo { addr: sp, size: 8 });
                let u = e.uop(Jump, &[REG_TMP0], &[]);
                u.branch = Some(BranchInfo { kind: BranchKind::Return, taken: true, target });
            }
            Op::Push => {
                let v = self.read(&i.src, 8);
                self.push_u64(v);
                let sp = self.gpr[4];
                let data = if let Some((m, a, s)) = self.mem_of(&i.src, 8) {
                    let u = e.uop(Load, &addr_regs(&m), &[REG_TMP0]);
                    u.mem = Some(MemInfo { addr: a, size: s });
                    REG_TMP0
                } else {
                    op_reg(&i.src)
                };
                let u = e.uop(Store, &[data], &[]);
                u.mem = Some(MemInfo { addr: sp, size: 8 });
            }
            Op::Pop => {
                let sp = self.gpr[4];
                let v = self.mem.read_u64(sp);
                self.gpr[4] = sp.wrapping_add(8);
                if let Some(m) = i.dst.mem() {
                    // pop [mem]: address computed with the incremented rsp.
                    let a = self.ea(m);
                    self.mem.write_u64(a, v);
                    let u = e.uop(Load, &[], &[REG_TMP0]);
                    u.mem = Some(MemInfo { addr: sp, size: 8 });
                    let ar = addr_regs(m);
                    let u = e.uop(Store, &[ar[0], ar[1], REG_TMP0], &[]);
                    u.mem = Some(MemInfo { addr: a, size: 8 });
                } else {
                    self.write(&i.dst, 8, v);
                    let u = e.uop(Load, &[], &[op_reg(&i.dst)]);
                    u.mem = Some(MemInfo { addr: sp, size: 8 });
                }
            }
            Op::Leave => {
                let bp = self.gpr[5];
                let v = self.mem.read_u64(bp);
                self.gpr[4] = bp.wrapping_add(8);
                self.gpr[5] = v;
                e.uop(IntAlu, &[5], &[4]);
                let u = e.uop(Load, &[4], &[5]);
                u.mem = Some(MemInfo { addr: bp, size: 8 });
            }
            Op::Cbw => {
                let half = sz / 2;
                let v = sext(self.get_reg(0, half), half) as u64;
                self.set_reg(0, sz, v);
                e.uop(IntAlu, &[0], &[0]);
            }
            Op::Cwd => {
                let v = sext(self.get_reg(0, sz), sz);
                self.set_reg(2, sz, if v < 0 { u64::MAX } else { 0 });
                e.uop(IntAlu, &[0, if sz == 2 { 2 } else { REG_NONE }], &[2]);
            }
            Op::Syscall => {
                self.do_syscall()?;
                self.gpr[1] = next;
                self.gpr[11] = self.rflags;
                let u = e.uop(System, &[0, 7, 6], &[0, 1]);
                u.serialize = true;
                // r11 = rflags (a uop has room for two destinations).
                e.uop(System, &[REG_RFLAGS], &[11]).serialize = true;
            }
            Op::Cpuid => {
                let leaf = self.gpr[0] as u32;
                // Only features the model implements are advertised: x87 (FPU,
                // with CMOV's fcmov), FXSR and SSE/SSE2 are implemented. MMX
                // stays set because it is architectural in x86-64 and runtimes
                // assume it; executing an MMX instruction fails with a clear error.
                let (a, b, c, d) = match leaf {
                    // The vendor string is a compatibility identifier that the
                    // C library requires, not a modelled design: glibc reads
                    // the cache leaves (2 and 4) and sizes memcpy and malloc
                    // from them only for the vendors it knows. With any other
                    // identifier the bundled OpenMP programs exhaust guest
                    // memory and the pthreads programs take other paths.
                    0 => (4u32, 0x756e_6547u32, 0x6c65_746eu32, 0x4965_6e69u32),
                    // family 6: FPU TSC CX8 CMOV MMX FXSR SSE SSE2 (edx), CX16 POPCNT (ecx); no SSE3+.
                    1 => (0x0006_06a0, 0, (1 << 13) | (1 << 23), CPUID1_EDX),
                    // Cache descriptors: one descriptor, 0xff = "see leaf 4".
                    2 => (0x0000_ff01, 0, 0, 0),
                    // Deterministic cache parameters (subleaf in ecx). C
                    // libraries size their copy strategies from them (glibc's
                    // memcpy picks its non-temporal threshold from the L3).
                    4 => cpuid_cache(self.gpr[1] as u32),
                    0x8000_0000 => (0x8000_0001, 0, 0, 0),
                    // LAHF/SAHF and LZCNT (ecx); SYSCALL, NX and long mode (edx).
                    0x8000_0001 => (0, 0, 1 | (1 << 5), (1 << 11) | (1 << 20) | (1 << 29)),
                    // A leaf above the maximum basic or extended leaf returns
                    // the highest basic leaf (as on hardware).
                    _ => cpuid_cache(self.gpr[1] as u32),
                };
                self.gpr[0] = a as u64;
                self.gpr[3] = b as u64;
                self.gpr[1] = c as u64;
                self.gpr[2] = d as u64;
                let u = e.uop(System, &[0, 1], &[0, 3]);
                u.serialize = true;
                // cpuid writes all of eax, ebx, ecx and edx.
                e.uop(System, &[0], &[1, 2]).serialize = true;
            }
            Op::Rdtsc => {
                // The time-stamp counter runs at the core clock.
                self.tsc = self.env.clock.cycles(self.instret);
                self.gpr[0] = self.tsc & 0xffff_ffff;
                self.gpr[2] = self.tsc >> 32;
                let u = e.uop(System, &[], &[0, 2]);
                u.serialize = true;
            }
            Op::Ud2 => return Err(SimError::IllegalInstruction { pc, raw: 0x0b0f }),
            Op::Int3 => {
                // A breakpoint trap: Linux delivers SIGTRAP, whose default
                // action ends the process (exit status 128 + 5, as `ebreak`
                // on RISC-V).
                self.exit = Some(128 + 5);
                e.uop(System, &[], &[]).serialize = true;
            }
            Op::Hlt => return Err(SimError::Other(format!("x86 #GP: hlt is privileged in user mode at pc 0x{pc:x}"))),
            Op::Fence(_) => {
                let u = e.uop(Fence, &[], &[]);
                u.serialize = true;
            }
            Op::Mxcsr { store } => {
                let mo = if store { &i.dst } else { &i.src };
                let (m, a, s) = self.mem_of(mo, 4).unwrap();
                if store {
                    self.write(mo, 4, self.mxcsr as u64);
                    let ar = addr_regs(&m);
                    e.uop(Store, &ar, &[]).mem = Some(MemInfo { addr: a, size: s });
                } else {
                    let v = self.read(mo, 4) as u32;
                    if v & !MXCSR_MASK != 0 {
                        return Err(SimError::Other(format!("x86 #GP: reserved MXCSR bits {v:#x} at pc 0x{pc:x}")));
                    }
                    self.set_mxcsr(v, pc)?;
                    // Like every load, it writes a (temporary) register.
                    e.uop(Load, &addr_regs(&m), &[REG_TMP0]).mem = Some(MemInfo { addr: a, size: s });
                }
            }
            Op::Movs | Op::Stos | Op::Lods | Op::Cmps | Op::Scas => {
                self.exec_string(i, pc, next, e);
            }
            Op::X87 { esc, modrm } => self.exec_x87(i, pc, esc, modrm, e)?,
            Op::Fwait => self.exec_fwait(pc, e)?,
            Op::Fxsave { store } => self.exec_fxsave(i, pc, store, e)?,
            Op::Cld | Op::Std | Op::Clc | Op::Stc | Op::Cmc => {
                match i.op {
                    Op::Cld => self.rflags &= !DF,
                    Op::Std => self.rflags |= DF,
                    Op::Clc => self.rflags &= !CF,
                    Op::Stc => self.rflags |= CF,
                    _ => self.rflags ^= CF,
                }
                e.uop(IntAlu, &[REG_RFLAGS], &[REG_RFLAGS]);
            }
            Op::Lahf => {
                let v = (self.rflags & 0xd5) | 2;
                self.set_reg(16, 1, v);
                e.uop(IntAlu, &[REG_RFLAGS, 0], &[0]);
            }
            Op::Sahf => {
                let ah = self.get_reg(16, 1);
                self.set_flags(CF | PF | AF | ZF | SF, ah);
                e.uop(IntAlu, &[0], &[REG_RFLAGS]);
            }
            Op::Pushf => {
                let f = self.rflags;
                self.push_u64(f);
                let u = e.uop(Store, &[REG_RFLAGS], &[]);
                u.mem = Some(MemInfo { addr: self.gpr[4], size: 8 });
            }
            Op::Popf => {
                let sp = self.gpr[4];
                let v = self.mem.read_u64(sp);
                self.gpr[4] = sp.wrapping_add(8);
                self.rflags = (v & (ARITH_FLAGS | DF | AC | ID)) | 0x202;
                let u = e.uop(Load, &[], &[REG_RFLAGS]);
                u.mem = Some(MemInfo { addr: sp, size: 8 });
            }
            Op::SseMov(kind) => self.exec_sse_mov(i, kind, e),
            Op::SseLogic(k) => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                let r = match k {
                    0 => a & b,
                    1 => !a & b,
                    2 => a | b,
                    _ => a ^ b,
                };
                self.write128(&i.dst, r);
                let zero = k == 3 && i.dst == i.src;
                if zero {
                    e.uop(SimdAlu, &[], &[op_reg(&i.dst)]);
                } else {
                    self.crack_xmm(e, SimdAlu, i, 16);
                }
            }
            Op::SseArith { op, packed, dbl } => {
                let a = self.read128(&i.dst);
                let b = if packed || !i.src.is_mem() {
                    self.read128(&i.src)
                } else {
                    self.read(&i.src, if dbl { 8 } else { 4 }) as u128
                };
                let lanes = if !packed {
                    1
                } else if dbl {
                    2
                } else {
                    4
                };
                let (w, lm) = if dbl { (64, u64::MAX as u128) } else { (32, u32::MAX as u128) };
                let mut mx = sse::Mx::new(self.mxcsr);
                let mut r = a;
                for l in 0..lanes {
                    let x = ((a >> (w * l)) & lm) as u64;
                    let y = ((b >> (w * l)) & lm) as u64;
                    let z = sse::arith(op, x, y, dbl, &mut mx) as u128;
                    r = (r & !(lm << (w * l))) | ((z & lm) << (w * l));
                }
                self.sse_flags(mx.flags, pc)?;
                self.write128(&i.dst, r);
                let class = match op {
                    0 | 2 | 5 | 6 => FpAdd,
                    1 => FpMul,
                    3 => FpDiv,
                    _ => FpSqrt,
                };
                let msz = if packed {
                    16
                } else if dbl {
                    8
                } else {
                    4
                };
                self.crack_xmm(e, class, i, msz);
            }
            Op::CvtSi2F { dbl } => {
                let v = sext(self.read(&i.src, i.size2), i.size2);
                let a = self.read128(&i.dst);
                let mut mx = sse::Mx::new(self.mxcsr);
                let z = sse::from_int(v, dbl, &mut mx) as u128;
                self.sse_flags(mx.flags, pc)?;
                let lm: u128 = if dbl { u64::MAX as u128 } else { u32::MAX as u128 };
                let r = (a & !lm) | z;
                self.write128(&i.dst, r);
                let d = op_reg(&i.dst);
                if let Some((m, a, s)) = self.mem_of(&i.src, i.size2) {
                    Self::crack(e, FpCvt, Role::Read, Some((&m, a, s)), &[d], &[d]);
                } else {
                    e.uop(FpCvt, &[op_reg(&i.src), d], &[d]);
                }
            }
            Op::CvtF2Si { dbl, trunc } => {
                let x = self.read(&i.src, if dbl { 8 } else { 4 });
                let mut mx = sse::Mx::new(self.mxcsr);
                let r = sse::to_int(x, dbl, trunc, sz as u32 * 8, &mut mx);
                self.sse_flags(mx.flags, pc)?;
                self.write(&i.dst, sz, r);
                if let Some((m, a, s)) = self.mem_of(&i.src, i.size2) {
                    Self::crack(e, FpCvt, Role::Read, Some((&m, a, s)), &[], &[op_reg(&i.dst)]);
                } else {
                    e.uop(FpCvt, &[op_reg(&i.src)], &[op_reg(&i.dst)]);
                }
            }
            Op::CvtF2F { to_dbl } => {
                let a = self.read128(&i.dst);
                let x = self.read(&i.src, if to_dbl { 4 } else { 8 });
                let mut mx = sse::Mx::new(self.mxcsr);
                let z = sse::convert(x, to_dbl, &mut mx) as u128;
                self.sse_flags(mx.flags, pc)?;
                let lm: u128 = if to_dbl { u64::MAX as u128 } else { u32::MAX as u128 };
                self.write128(&i.dst, (a & !lm) | z);
                self.crack_xmm(e, FpCvt, i, if to_dbl { 4 } else { 8 });
            }
            Op::Ucomi { dbl, signal } => {
                let w = if dbl { 8 } else { 4 };
                let (x, y) = (self.read(&i.dst, w), self.read(&i.src, w));
                let mut mx = sse::Mx::new(self.mxcsr);
                let c = sse::compare(x, y, dbl, signal, &mut mx);
                self.sse_flags(mx.flags, pc)?;
                let f = match c {
                    f80::Cmp::Unordered => ZF | PF | CF,
                    f80::Cmp::Greater => 0,
                    f80::Cmp::Less => CF,
                    f80::Cmp::Equal => ZF,
                };
                self.set_flags(ARITH_FLAGS, f);
                let d = op_reg(&i.dst);
                if let Some((m, a, s)) = self.mem_of(&i.src, if dbl { 8 } else { 4 }) {
                    Self::crack(e, FpAdd, Role::Read, Some((&m, a, s)), &[d], &[REG_RFLAGS]);
                } else {
                    e.uop(FpAdd, &[d, op_reg(&i.src)], &[REG_RFLAGS]);
                }
            }
            Op::Padd(l) | Op::Psub(l) | Op::Pcmpeq(l) => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                let bits = l as u32 * 8;
                let lm: u128 = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
                let mut r = 0u128;
                for k in 0..(128 / bits) {
                    let x = (a >> (k * bits)) & lm;
                    let y = (b >> (k * bits)) & lm;
                    let z = match i.op {
                        Op::Padd(_) => x.wrapping_add(y) & lm,
                        Op::Psub(_) => x.wrapping_sub(y) & lm,
                        _ => {
                            if x == y {
                                lm
                            } else {
                                0
                            }
                        }
                    };
                    r |= z << (k * bits);
                }
                self.write128(&i.dst, r);
                self.crack_xmm(e, SimdAlu, i, 16);
            }
            Op::Punpck { lane, high } => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                let bits = lane as u32 * 8;
                let lm: u128 = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
                let base = if high { 64 } else { 0 };
                let mut r = 0u128;
                for k in 0..(64 / bits) {
                    let x = (a >> (base + k * bits)) & lm;
                    let y = (b >> (base + k * bits)) & lm;
                    r |= x << (2 * k * bits);
                    r |= y << ((2 * k + 1) * bits);
                }
                self.write128(&i.dst, r);
                self.crack_xmm(e, SimdAlu, i, 16);
            }
            Op::Pshufd => {
                let b = self.read128(&i.src);
                let imm = self.read(&i.src2, 1) as u32;
                let mut r = 0u128;
                for k in 0..4 {
                    let sel = (imm >> (2 * k)) & 3;
                    r |= ((b >> (32 * sel)) & 0xffff_ffff) << (32 * k);
                }
                self.write128(&i.dst, r);
                let d = op_reg(&i.dst);
                if let Some((m, a, s)) = self.mem_of(&i.src, 16) {
                    Self::crack(e, SimdAlu, Role::Read, Some((&m, a, s)), &[], &[d]);
                } else {
                    e.uop(SimdAlu, &[op_reg(&i.src)], &[d]);
                }
            }
            Op::Pshufw { high } => {
                let b = self.read128(&i.src);
                let imm = self.read(&i.src2, 1) as u32;
                let base = if high { 64 } else { 0 };
                let half = (b >> base) as u64;
                let mut h = 0u64;
                for k in 0..4 {
                    let sel = (imm >> (2 * k)) & 3;
                    h |= ((half >> (16 * sel)) & 0xffff) << (16 * k);
                }
                let keep: u128 = if high { u64::MAX as u128 } else { (u64::MAX as u128) << 64 };
                let r = (b & keep) | ((h as u128) << base);
                self.write128(&i.dst, r);
                let d = op_reg(&i.dst);
                if let Some((m, a, s)) = self.mem_of(&i.src, 16) {
                    Self::crack(e, SimdAlu, Role::Read, Some((&m, a, s)), &[], &[d]);
                } else {
                    e.uop(SimdAlu, &[op_reg(&i.src)], &[d]);
                }
            }
            Op::Pshift { lane, kind } => {
                let a = self.read128(&i.dst);
                let cnt = match i.src {
                    Operand::Imm(v) => v as u64 & 0xff,
                    _ => self.read128(&i.src) as u64,
                };
                let r = if kind >= 3 {
                    let bytes = cnt.min(16) as u32;
                    if bytes >= 16 {
                        0
                    } else if kind == 3 {
                        a >> (8 * bytes)
                    } else {
                        a << (8 * bytes)
                    }
                } else {
                    let bits = lane as u32 * 8;
                    let lm: u128 = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
                    let mut r = 0u128;
                    for k in 0..(128 / bits) {
                        let x = ((a >> (k * bits)) & lm) as u64;
                        let z = match kind {
                            0 => {
                                if cnt >= bits as u64 {
                                    0
                                } else {
                                    x >> cnt
                                }
                            }
                            1 => {
                                let sx = (x << (64 - bits)) as i64 >> (64 - bits);
                                (sx >> cnt.min(63)) as u64
                            }
                            _ => {
                                if cnt >= bits as u64 {
                                    0
                                } else {
                                    x << cnt
                                }
                            }
                        };
                        r |= (z as u128 & lm) << (k * bits);
                    }
                    r
                };
                self.write128(&i.dst, r);
                if matches!(i.src, Operand::Imm(_)) {
                    e.uop(SimdAlu, &[op_reg(&i.dst)], &[op_reg(&i.dst)]);
                } else {
                    self.crack_xmm(e, SimdAlu, i, 16);
                }
            }
            Op::Pcmpgt(l) => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                let bits = l as u32 * 8;
                let lm: u128 = (1u128 << bits) - 1;
                let mut r = 0u128;
                for k in 0..(128 / bits) {
                    let x = (((a >> (k * bits)) & lm) as u64) << (64 - bits);
                    let y = (((b >> (k * bits)) & lm) as u64) << (64 - bits);
                    if (x as i64) > (y as i64) {
                        r |= lm << (k * bits);
                    }
                }
                self.write128(&i.dst, r);
                self.crack_xmm(e, SimdAlu, i, 16);
            }
            Op::PInt(code) => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                self.write128(&i.dst, pint(code, a, b));
                let class = if matches!(code, 0xd5 | 0xe4 | 0xe5 | 0xf5 | 0xf6) { SimdMul } else { SimdAlu };
                self.crack_xmm(e, class, i, 16);
            }
            Op::Pmuludq => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                let lo = (a as u32 as u64) * (b as u32 as u64);
                let hi = ((a >> 64) as u32 as u64) * ((b >> 64) as u32 as u64);
                self.write128(&i.dst, lo as u128 | ((hi as u128) << 64));
                self.crack_xmm(e, SimdMul, i, 16);
            }
            Op::Shufp { dbl } => {
                let a = self.read128(&i.dst);
                let b = self.read128(&i.src);
                let imm = self.read(&i.src2, 1) as u32;
                let r = if dbl {
                    let x = (a >> (64 * (imm & 1))) as u64;
                    let y = (b >> (64 * ((imm >> 1) & 1))) as u64;
                    x as u128 | ((y as u128) << 64)
                } else {
                    let pick = |v: u128, s: u32| (v >> (32 * s)) as u32 as u128;
                    pick(a, imm & 3)
                        | (pick(a, (imm >> 2) & 3) << 32)
                        | (pick(b, (imm >> 4) & 3) << 64)
                        | (pick(b, (imm >> 6) & 3) << 96)
                };
                self.write128(&i.dst, r);
                self.crack_xmm(e, SimdAlu, i, 16);
            }
            Op::Cvtp(k) => {
                // cvtdq2pd and cvtps2pd read only 64 bits (m64).
                let half = matches!(k, 0 | 6);
                let b = if half && i.src.is_mem() { self.read(&i.src, 8) as u128 } else { self.read128(&i.src) };
                let d32 = |v: u128, n: u32| (v >> (32 * n)) as u32 as u64;
                let d64 = |v: u128, n: u32| (v >> (64 * n)) as u64;
                let mut mx = sse::Mx::new(self.mxcsr);
                let mx = &mut mx;
                let r: u128 = match k {
                    0 => (0..2)
                        .fold(0, |acc, n| acc | (sse::from_int(d32(b, n) as i32 as i64, true, mx) as u128) << (64 * n)),
                    1 | 2 => (0..2)
                        .fold(0, |acc, n| acc | (sse::to_int(d64(b, n), true, k == 1, 32, mx) as u128) << (32 * n)),
                    3 => (0..4).fold(0, |acc, n| {
                        acc | (sse::from_int(d32(b, n) as i32 as i64, false, mx) as u128) << (32 * n)
                    }),
                    4 | 5 => (0..4)
                        .fold(0, |acc, n| acc | (sse::to_int(d32(b, n), false, k == 4, 32, mx) as u128) << (32 * n)),
                    6 => (0..2).fold(0, |acc, n| acc | (sse::convert(d32(b, n), true, mx) as u128) << (64 * n)),
                    _ => (0..2).fold(0, |acc, n| acc | (sse::convert(d64(b, n), false, mx) as u128) << (32 * n)),
                };
                let flags = mx.flags;
                self.sse_flags(flags, pc)?;
                self.write128(&i.dst, r);
                let d = op_reg(&i.dst);
                if let Some((m, a, s)) = self.mem_of(&i.src, if half { 8 } else { 16 }) {
                    Self::crack(e, FpCvt, Role::Read, Some((&m, a, s)), &[], &[d]);
                } else {
                    e.uop(FpCvt, &[op_reg(&i.src)], &[d]);
                }
            }
            Op::SseCmp { packed, dbl } => {
                let a = self.read128(&i.dst);
                let b = if packed || !i.src.is_mem() {
                    self.read128(&i.src)
                } else {
                    self.read(&i.src, if dbl { 8 } else { 4 }) as u128
                };
                let pred = self.read(&i.src2, 1) as u8;
                let (lanes, w) = match (packed, dbl) {
                    (false, _) => (1, if dbl { 64 } else { 32 }),
                    (true, true) => (2, 64),
                    (true, false) => (4, 32),
                };
                let lm: u128 = if w == 64 { u64::MAX as u128 } else { u32::MAX as u128 };
                let mut mx = sse::Mx::new(self.mxcsr);
                let mut r = a;
                for l in 0..lanes {
                    let x = ((a >> (w * l)) & lm) as u64;
                    let y = ((b >> (w * l)) & lm) as u64;
                    // lt, le, nlt and nle signal on quiet NaNs.
                    let signal = matches!(pred & 7, 1 | 2 | 5 | 6);
                    let c = sse::compare(x, y, dbl, signal, &mut mx);
                    let (lt, eq, un) = (c == f80::Cmp::Less, c == f80::Cmp::Equal, c == f80::Cmp::Unordered);
                    let t = match pred & 7 {
                        0 => eq,
                        1 => lt,
                        2 => lt || eq,
                        3 => un,
                        4 => !eq,
                        5 => !lt,
                        6 => !(lt || eq),
                        _ => !un,
                    };
                    r = (r & !(lm << (w * l))) | if t { lm << (w * l) } else { 0 };
                }
                self.sse_flags(mx.flags, pc)?;
                self.write128(&i.dst, r);
                let msz = if packed {
                    16
                } else if dbl {
                    8
                } else {
                    4
                };
                self.crack_xmm(e, FpAdd, i, msz);
            }
            Op::Pinsrw => {
                let v = self.read(&i.src, 2) as u128;
                let sh = 16 * (self.read(&i.src2, 1) & 7) as u32;
                let a = self.read128(&i.dst);
                self.write128(&i.dst, (a & !(0xffffu128 << sh)) | (v << sh));
                let d = op_reg(&i.dst);
                if let Some((m, a, s)) = self.mem_of(&i.src, 2) {
                    Self::crack(e, SimdAlu, Role::Read, Some((&m, a, s)), &[d], &[d]);
                } else {
                    e.uop(SimdAlu, &[d, op_reg(&i.src)], &[d]);
                }
            }
            Op::Pextrw => {
                let sh = 16 * (self.read(&i.src2, 1) & 7) as u32;
                let v = (self.read128(&i.src) >> sh) as u64 & 0xffff;
                self.write(&i.dst, 4, v);
                e.uop(SimdAlu, &[op_reg(&i.src)], &[op_reg(&i.dst)]);
            }
            Op::CmpxchgWide => {
                let (m, a, s) = self.mem_of(&i.dst, sz).unwrap();
                if sz == 16 && a % 16 != 0 {
                    return Err(SimError::Other(format!("x86 #GP: misaligned cmpxchg16b operand at pc 0x{pc:x}")));
                }
                let h = sz / 2;
                let lo = self.mem.read_sized(a, h);
                let hi = self.mem.read_sized(a.wrapping_add(h as u64), h);
                let (rax, rdx) = (self.get_reg(0, h), self.get_reg(2, h));
                if lo == rax && hi == rdx {
                    self.set_flags(ZF, ZF);
                    let (nl, nh) = (self.get_reg(3, h), self.get_reg(1, h));
                    self.mem.write_sized(a, h, nl);
                    self.mem.write_sized(a.wrapping_add(h as u64), h, nh);
                } else {
                    self.set_flags(ZF, 0);
                    // The destination is always written back (locked RMW).
                    self.mem.write_sized(a, h, lo);
                    self.mem.write_sized(a.wrapping_add(h as u64), h, hi);
                    self.set_reg(0, h, lo);
                    self.set_reg(2, h, hi);
                }
                // The compare value rdx:rax and the new value rcx:rbx are
                // gathered into a temporary: an atomic uop has room for three sources.
                e.uop(IntAlu, &[0, 2, 3], &[REG_TMP1]);
                e.uop(IntAlu, &[REG_TMP1, 1], &[REG_TMP1]);
                Self::atomic(e, &m, a, s, &[REG_TMP1], &[REG_TMP0, REG_RFLAGS]);
                e.uop(IntAlu, &[REG_TMP0, 0, 2], &[0, 2]);
            }
            Op::Pmovmskb | Op::Movmsk { .. } => {
                let v = self.read128(&i.src);
                let (n, w) = match i.op {
                    Op::Pmovmskb => (16, 8),
                    Op::Movmsk { dbl: true } => (2, 64),
                    _ => (4, 32),
                };
                let mut r = 0u64;
                for k in 0..n {
                    r |= (((v >> (k * w + w - 1)) & 1) as u64) << k;
                }
                self.write(&i.dst, 4, r);
                e.uop(SimdAlu, &[op_reg(&i.src)], &[op_reg(&i.dst)]);
            }
        }
        Ok(())
    }

    /// Generic two-operand xmm op: dst = f(dst, src/mem).
    fn crack_xmm(&self, e: &mut Emit, class: OpClass, i: &Inst, msz: u8) {
        let d = op_reg(&i.dst);
        if let Some((m, a, s)) = self.mem_of(&i.src, msz) {
            Self::crack(e, class, Role::Read, Some((&m, a, s)), &[d], &[d]);
        } else {
            e.uop(class, &[d, op_reg(&i.src)], &[d]);
        }
    }

    fn exec_sse_mov(&mut self, i: &Inst, kind: SseMov, e: &mut Emit) {
        use OpClass::*;
        let d = op_reg(&i.dst);
        let s = op_reg(&i.src);
        match kind {
            SseMov::Vec128(_) => {
                let v = self.read128(&i.src);
                self.write128(&i.dst, v);
                if let Some((m, a, sz)) = self.mem_of(&i.src, 16) {
                    Self::crack(e, Load, Role::Read, Some((&m, a, sz)), &[], &[d]);
                } else if let Some((m, a, sz)) = self.mem_of(&i.dst, 16) {
                    Self::crack(e, Store, Role::Write, Some((&m, a, sz)), &[s], &[]);
                } else {
                    e.uop(SimdAlu, &[s], &[d]);
                }
            }
            SseMov::Scalar(w) => {
                let lm: u128 = if w == 8 { u64::MAX as u128 } else { u32::MAX as u128 };
                match (&i.dst, &i.src) {
                    (Operand::Xmm(_), Operand::Xmm(_)) => {
                        let a = self.read128(&i.dst);
                        let b = self.read128(&i.src);
                        self.write128(&i.dst, (a & !lm) | (b & lm));
                        e.uop(SimdAlu, &[d, s], &[d]);
                    }
                    (Operand::Xmm(_), Operand::Mem(_)) => {
                        let v = self.read(&i.src, w) as u128;
                        self.write128(&i.dst, v);
                        let (m, a, sz) = self.mem_of(&i.src, w).unwrap();
                        Self::crack(e, Load, Role::Read, Some((&m, a, sz)), &[], &[d]);
                    }
                    _ => {
                        let v = self.read128(&i.src) as u64;
                        self.write(&i.dst, w, v);
                        let (m, a, sz) = self.mem_of(&i.dst, w).unwrap();
                        Self::crack(e, Store, Role::Write, Some((&m, a, sz)), &[s], &[]);
                    }
                }
            }
            SseMov::ToXmm(w) => {
                let v = self.read(&i.src, w) as u128;
                self.write128(&i.dst, v);
                if let Some((m, a, sz)) = self.mem_of(&i.src, w) {
                    Self::crack(e, Load, Role::Read, Some((&m, a, sz)), &[], &[d]);
                } else {
                    e.uop(SimdAlu, &[s], &[d]);
                }
            }
            SseMov::FromXmm(w) => {
                let v = self.read128(&i.src) as u64;
                self.write(&i.dst, w, v);
                if let Some((m, a, sz)) = self.mem_of(&i.dst, w) {
                    Self::crack(e, Store, Role::Write, Some((&m, a, sz)), &[s], &[]);
                } else {
                    e.uop(SimdAlu, &[s], &[d]);
                }
            }
            SseMov::QLoad => {
                let v = if i.src.is_mem() { self.read(&i.src, 8) } else { self.read128(&i.src) as u64 };
                self.write128(&i.dst, v as u128);
                if let Some((m, a, sz)) = self.mem_of(&i.src, 8) {
                    Self::crack(e, Load, Role::Read, Some((&m, a, sz)), &[], &[d]);
                } else {
                    e.uop(SimdAlu, &[s], &[d]);
                }
            }
            SseMov::QStore => {
                let v = self.read128(&i.src) as u64;
                if i.dst.is_mem() {
                    self.write(&i.dst, 8, v);
                    let (m, a, sz) = self.mem_of(&i.dst, 8).unwrap();
                    Self::crack(e, Store, Role::Write, Some((&m, a, sz)), &[s], &[]);
                } else {
                    self.write128(&i.dst, v as u128);
                    e.uop(SimdAlu, &[s], &[d]);
                }
            }
            SseMov::Half { high, store } => {
                let sh = if high { 64 } else { 0 };
                if store {
                    let v = (self.read128(&i.src) >> sh) as u64;
                    self.write(&i.dst, 8, v);
                    let (m, a, sz) = self.mem_of(&i.dst, 8).unwrap_or((
                        MemRef { base: NO_REG, index: NO_REG, scale: 1, disp: 0, seg: Seg::None, addr32: false },
                        0,
                        8,
                    ));
                    Self::crack(e, Store, Role::Write, Some((&m, a, sz)), &[s], &[]);
                } else {
                    let a = self.read128(&i.dst);
                    let v: u64 = match &i.src {
                        // movhlps (low <- src.high) / movlhps (high <- src.low)
                        Operand::Xmm(_) => {
                            let b = self.read128(&i.src);
                            if high {
                                b as u64
                            } else {
                                (b >> 64) as u64
                            }
                        }
                        _ => self.read(&i.src, 8),
                    };
                    let keep: u128 = if high { u64::MAX as u128 } else { (u64::MAX as u128) << 64 };
                    self.write128(&i.dst, (a & keep) | ((v as u128) << sh));
                    if let Some((m, a, sz)) = self.mem_of(&i.src, 8) {
                        Self::crack(e, Load, Role::Read, Some((&m, a, sz)), &[d], &[d]);
                    } else {
                        e.uop(SimdAlu, &[d, s], &[d]);
                    }
                }
            }
        }
    }

    /// The string instructions. Each (rep) iteration is one dynamic
    /// instruction: the access, the pointer updates (ALU micro-ops: stores
    /// write no register), and with a rep prefix the count update and a
    /// conditional branch back to the instruction while it repeats.
    fn exec_string(&mut self, i: &Inst, pc: u64, next: u64, e: &mut Emit) {
        use OpClass::*;
        let sz = i.size;
        let rep = i.rep != 0;
        let cmp = matches!(i.op, Op::Cmps | Op::Scas);
        // A 0x67 prefix: ECX, ESI and EDI, updated as 32-bit registers.
        let a32 = i.size2 == 4;
        let amask = if a32 { u32::MAX as u64 } else { u64::MAX };
        if rep && self.gpr[1] & amask == 0 {
            // Nothing to do: the loop exits at once.
            let u = e.uop(Branch, &[1], &[]);
            u.branch = Some(BranchInfo { kind: BranchKind::Cond, taken: false, target: pc });
            return;
        }
        let step: u64 = if self.rflags & DF != 0 { (sz as u64).wrapping_neg() } else { sz as u64 };
        let (rsi, rdi) = (self.gpr[6] & amask, self.gpr[7] & amask);
        let adv = |r: u64| r.wrapping_add(step) & amask;
        let mut cmp_eq = true;
        match i.op {
            Op::Movs => {
                let v = self.mem.read_sized(rsi, sz);
                self.mem.write_sized(rdi, sz, v);
                self.gpr[6] = adv(rsi);
                self.gpr[7] = adv(rdi);
                let u = e.uop(Load, &[6], &[REG_TMP0, 6]);
                u.mem = Some(MemInfo { addr: rsi, size: sz });
                let u = e.uop(Store, &[7, REG_TMP0], &[]);
                u.mem = Some(MemInfo { addr: rdi, size: sz });
                e.uop(IntAlu, &[7], &[7]);
            }
            Op::Stos => {
                let v = self.get_reg(0, sz);
                self.mem.write_sized(rdi, sz, v);
                self.gpr[7] = adv(rdi);
                let u = e.uop(Store, &[7, 0], &[]);
                u.mem = Some(MemInfo { addr: rdi, size: sz });
                e.uop(IntAlu, &[7], &[7]);
            }
            Op::Lods => {
                let v = self.mem.read_sized(rsi, sz);
                self.set_reg(0, sz, v);
                self.gpr[6] = adv(rsi);
                let merge = if sz < 4 { 0 } else { REG_NONE };
                let u = e.uop(Load, &[6, merge], &[0, 6]);
                u.mem = Some(MemInfo { addr: rsi, size: sz });
            }
            Op::Cmps => {
                let a = self.mem.read_sized(rsi, sz);
                let b = self.mem.read_sized(rdi, sz);
                let (_, f) = Self::sub_flags(a, b, 0, sz);
                self.set_flags(ARITH_FLAGS, f);
                cmp_eq = a & mask(sz) == b & mask(sz);
                self.gpr[6] = adv(rsi);
                self.gpr[7] = adv(rdi);
                let u = e.uop(Load, &[6], &[REG_TMP0, 6]);
                u.mem = Some(MemInfo { addr: rsi, size: sz });
                let u = e.uop(Load, &[7], &[REG_TMP1, 7]);
                u.mem = Some(MemInfo { addr: rdi, size: sz });
                e.uop(IntAlu, &[REG_TMP0, REG_TMP1], &[REG_RFLAGS]);
            }
            _ => {
                // scas
                let a = self.get_reg(0, sz);
                let b = self.mem.read_sized(rdi, sz);
                let (_, f) = Self::sub_flags(a, b, 0, sz);
                self.set_flags(ARITH_FLAGS, f);
                cmp_eq = a == b & mask(sz);
                self.gpr[7] = adv(rdi);
                let u = e.uop(Load, &[7], &[REG_TMP0, 7]);
                u.mem = Some(MemInfo { addr: rdi, size: sz });
                e.uop(IntAlu, &[0, REG_TMP0], &[REG_RFLAGS]);
            }
        }
        if rep {
            self.gpr[1] = self.gpr[1].wrapping_sub(1) & amask;
            e.uop(IntAlu, &[1], &[1]);
            let cont = self.gpr[1] != 0 && (!cmp || (if i.rep == 1 { cmp_eq } else { !cmp_eq }));
            self.rip = if cont { pc } else { next };
            let srcs: &[ArchReg] = if cmp { &[1, REG_RFLAGS] } else { &[1] };
            let u = e.uop(Branch, srcs, &[]);
            u.branch = Some(BranchInfo { kind: BranchKind::Cond, taken: cont, target: pc });
        }
    }
}

impl Frontend for X86Frontend {
    fn set_hart_id(&mut self, id: u64) {
        self.hart_id = id;
    }
    fn unknown_syscalls(&self) -> std::collections::BTreeMap<u64, u64> {
        self.env.unknown_syscalls().clone()
    }
    fn set_strict_syscalls(&mut self, on: bool) {
        self.env.set_strict(on);
    }

    fn attach_custom(&mut self, port: crate::ext::CustomPort, hart: u32) {
        // x86 programs reach their units through the `SIMPIPE_CX` system call.
        self.env.custom = Some((port, hart));
    }

    fn attach_gpu(&mut self, dev: crate::hetero::DeviceHandle) {
        self.env.gpu = Some(dev);
    }

    fn isa(&self) -> Isa {
        Isa::X86
    }

    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        self.step_impl(out, true)
    }

    fn step_untimed(&mut self, scratch: &mut Vec<MicroOp>) -> SimResult<bool> {
        scratch.clear();
        self.step_impl(scratch, false)
    }

    fn exit_code(&self) -> Option<i64> {
        self.arch().exit
    }

    fn pc(&self) -> Addr {
        self.arch().rip
    }

    fn instret(&self) -> u64 {
        self.arch().instret
    }

    fn disasm(&mut self, pc: Addr) -> (String, u8) {
        let mut buf = [0u8; 16];
        self.mem.peek_bytes(pc, &mut buf);
        match decode(&buf, pc) {
            Ok(i) => (disasm::format(&i, pc), i.len),
            Err(_) => (format!(".byte 0x{:02x}", buf[0]), 1),
        }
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
        let mut v: Vec<RegValue> =
            GPR_NAMES.iter().zip(self.gpr.iter()).map(|(n, &x)| RegValue { name: n.to_string(), value: x }).collect();
        v.push(RegValue { name: "rip".into(), value: self.rip });
        v.push(RegValue { name: "rflags".into(), value: self.rflags });
        v.push(RegValue { name: "fs_base".into(), value: self.fs_base });
        for (k, x) in self.xmm.iter().enumerate() {
            v.push(RegValue { name: format!("xmm{k}.lo"), value: *x as u64 });
            v.push(RegValue { name: format!("xmm{k}.hi"), value: (*x >> 64) as u64 });
        }
        v
    }

    fn memory(&mut self) -> &mut GuestMemory {
        &mut self.mem
    }

    fn reg_name(&self, r: u16) -> String {
        match r {
            0..=15 => GPR_NAMES[r as usize].to_string(),
            16 => "rflags".into(),
            32..=47 => format!("xmm{}", r - 32),
            48..=55 => format!("fpr{}", r - 48),
            56 => "fpsw".into(),
            64..=71 => format!("tmp{}", r - 64),
            _ => format!("r{r}"),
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
        self.save_state(e);
        Ok(())
    }

    fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        self.env.written_files()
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
        let dc = (
            std::mem::take(&mut self.dc_tag),
            std::mem::take(&mut self.dc_raw),
            std::mem::take(&mut self.dc_raw2),
            std::mem::take(&mut self.dc_inst),
        );
        let spec = self.spec_saved.take();
        let mut child = Box::new(self.clone());
        self.mem = mem;
        self.env = env;
        (self.dc_tag, self.dc_raw, self.dc_raw2, self.dc_inst) = dc;
        self.spec_saved = spec;
        child.gpr[0] = 0;
        if stack != 0 {
            child.gpr[4] = stack;
        }
        if let Some(fs) = tls {
            child.fs_base = fs;
        }
        Some(child)
    }

    fn set_syscall_return(&mut self, value: i64) {
        self.gpr[0] = value as u64;
    }

    /// 16 GPRs + RFLAGS.
    fn arch_int_regs(&self) -> u32 {
        crate::types::Isa::X86.arch_regs().0
    }

    fn arch_fp_regs(&self) -> u32 {
        crate::types::Isa::X86.arch_regs().1
    }

    fn flags_reg(&self) -> Option<ArchReg> {
        Some(REG_RFLAGS)
    }
}

#[cfg(test)]
mod tests;

/// Mnemonic of an SSE2 packed-integer op handled by [`pint`].
pub fn pint_name(code: u8) -> &'static str {
    match code {
        0x63 => "packsswb",
        0x67 => "packuswb",
        0x6b => "packssdw",
        0xd5 => "pmullw",
        0xd8 => "psubusb",
        0xd9 => "psubusw",
        0xda => "pminub",
        0xdc => "paddusb",
        0xdd => "paddusw",
        0xde => "pmaxub",
        0xe0 => "pavgb",
        0xe3 => "pavgw",
        0xe4 => "pmulhuw",
        0xe5 => "pmulhw",
        0xe8 => "psubsb",
        0xe9 => "psubsw",
        0xea => "pminsw",
        0xec => "paddsb",
        0xed => "paddsw",
        0xee => "pmaxsw",
        0xf5 => "pmaddwd",
        0xf6 => "psadbw",
        _ => "pint?",
    }
}

#[inline]
fn lane(v: u128, k: usize, bits: usize) -> u64 {
    ((v >> (k * bits)) as u64) & (if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 })
}

/// Execute an SSE2 packed-integer binary op (dst op= src).
pub fn pint(code: u8, a: u128, b: u128) -> u128 {
    let mut r = 0u128;
    let put = |r: &mut u128, k: usize, bits: usize, v: u64| {
        let m = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        *r |= ((v & m) as u128) << (k * bits);
    };
    let s8 = |v: u64| v as u8 as i8 as i64;
    let s16 = |v: u64| v as u16 as i16 as i64;
    let s32 = |v: u64| v as u32 as i32 as i64;
    match code {
        // Packs: a's lanes form the low half, b's the high half.
        0x63 | 0x67 => {
            for k in 0..16 {
                let src = if k < 8 { lane(a, k, 16) } else { lane(b, k - 8, 16) };
                let v = s16(src);
                let out = if code == 0x63 { v.clamp(-128, 127) as u64 } else { v.clamp(0, 255) as u64 };
                put(&mut r, k, 8, out);
            }
        }
        0x6b => {
            for k in 0..8 {
                let src = if k < 4 { lane(a, k, 32) } else { lane(b, k - 4, 32) };
                put(&mut r, k, 16, s32(src).clamp(-32768, 32767) as u64);
            }
        }
        0xd5 | 0xe4 | 0xe5 => {
            for k in 0..8 {
                let (x, y) = (lane(a, k, 16), lane(b, k, 16));
                let v = match code {
                    0xd5 => x.wrapping_mul(y),
                    0xe4 => (x * y) >> 16,
                    _ => ((s16(x) * s16(y)) >> 16) as u64,
                };
                put(&mut r, k, 16, v);
            }
        }
        0xf5 => {
            for k in 0..4 {
                let p0 = s16(lane(a, 2 * k, 16)) * s16(lane(b, 2 * k, 16));
                let p1 = s16(lane(a, 2 * k + 1, 16)) * s16(lane(b, 2 * k + 1, 16));
                put(&mut r, k, 32, (p0 + p1) as u64);
            }
        }
        0xf6 => {
            for half in 0..2 {
                let mut sum = 0u64;
                for k in 0..8 {
                    sum += lane(a, half * 8 + k, 8).abs_diff(lane(b, half * 8 + k, 8));
                }
                put(&mut r, half, 64, sum);
            }
        }
        _ => {
            // Element-wise byte/word ops.
            let bits = if matches!(code, 0xd8 | 0xda | 0xdc | 0xde | 0xe0 | 0xe8 | 0xec) { 8 } else { 16 };
            for k in 0..128 / bits {
                let (x, y) = (lane(a, k, bits), lane(b, k, bits));
                let (sx, sy) = if bits == 8 { (s8(x), s8(y)) } else { (s16(x), s16(y)) };
                let (smin, smax) = if bits == 8 { (-128i64, 127i64) } else { (-32768, 32767) };
                let umax = (1u64 << bits) - 1;
                let v = match code {
                    0xd8 | 0xd9 => x.saturating_sub(y),
                    0xdc | 0xdd => (x + y).min(umax),
                    0xda => x.min(y),
                    0xde => x.max(y),
                    0xe0 | 0xe3 => (x + y + 1) >> 1,
                    0xe8 | 0xe9 => (sx - sy).clamp(smin, smax) as u64,
                    0xec | 0xed => (sx + sy).clamp(smin, smax) as u64,
                    0xea => sx.min(sy) as u64,
                    0xee => sx.max(sy) as u64,
                    _ => 0,
                };
                put(&mut r, k, bits, v);
            }
        }
    }
    r
}

#[cfg(test)]
mod pint_tests {
    use super::pint;
    fn w(v: &[i16]) -> u128 {
        v.iter().enumerate().fold(0u128, |acc, (k, &x)| acc | ((x as u16 as u128) << (16 * k)))
    }
    #[test]
    fn pmaddwd_packssdw_pminub() {
        let a = w(&[1, 2, 3, 4, -5, 6, 7, 8]);
        let b = w(&[10, 20, 30, 40, 50, 60, 70, 80]);
        let r = pint(0xf5, a, b);
        let lanes: Vec<i32> = (0..4).map(|k| (r >> (32 * k)) as u32 as i32).collect();
        assert_eq!(lanes, vec![50, 250, 110, 1130]);
        let big = (100000i32 as u32 as u128) | ((-100000i32 as u32 as u128) << 32);
        let p = pint(0x6b, big, 0);
        assert_eq!(p as u16 as i16, 32767);
        assert_eq!((p >> 16) as u16 as i16, -32768);
        assert_eq!(pint(0xda, 0x05ff, 0x0710) & 0xffff, 0x0510);
        assert_eq!(pint(0xdc, 0xf0, 0x20) & 0xff, 0xff);
        assert_eq!(pint(0xf6, 0x0102, 0x0301) & 0xffff_ffff_ffff_ffff, 3);
    }
}

#[cfg(test)]
mod file_syscall_tests {
    use super::X86Frontend;
    use crate::isa::{run_functional, Frontend};

    const BASE: u64 = 0x40_0000;
    const AT_FDCWD: i32 = -100;

    /// Machine code making x86-64 syscalls (number, up to five arguments;
    /// a `Str` argument is the address of a NUL-terminated string), storing
    /// each result at `BASE + 0xc00 + 8 * i`, then returning 0.
    enum Arg {
        Int(i32),
        Str(&'static str),
    }

    fn program(calls: &[(u32, Vec<Arg>)]) -> Vec<u8> {
        let mut code = Vec::new();
        let mut strings: Vec<u8> = Vec::new();
        // rdi, rsi, rdx, r10, r8 as (REX, ModRM) of `mov r64, imm32`.
        let regs = [(0x48u8, 0xc7u8), (0x48, 0xc6), (0x48, 0xc2), (0x49, 0xc2), (0x49, 0xc0)];
        for (i, (nr, args)) in calls.iter().enumerate() {
            code.extend([0x48, 0xc7, 0xc0]);
            code.extend(nr.to_le_bytes());
            for (k, a) in args.iter().enumerate() {
                let v = match a {
                    Arg::Int(v) => *v,
                    Arg::Str(s) => {
                        let at = BASE as i32 + 0x800 + strings.len() as i32;
                        strings.extend(s.as_bytes());
                        strings.push(0);
                        at
                    }
                };
                code.extend([regs[k].0, 0xc7, regs[k].1]);
                code.extend(v.to_le_bytes());
            }
            code.extend([0x0f, 0x05]); // syscall
            code.extend([0x48, 0x89, 0x04, 0x25]); // mov [abs32], rax
            code.extend((BASE as u32 + 0xc00 + 8 * i as u32).to_le_bytes());
        }
        code.extend([0x31, 0xc0, 0xc3]); // xor eax, eax; ret
        assert!(code.len() <= 0x800 && strings.len() <= 0x400);
        code.resize(0x800, 0x90);
        code.extend(strings);
        code.resize(0x1000, 0);
        code
    }

    #[test]
    fn legacy_and_at_file_calls_map_to_the_generic_ones() {
        use Arg::*;
        let calls = vec![
            (85, vec![Str("/f"), Int(0o644)]),                                   // creat -> 3
            (1, vec![Int(3), Str("abc"), Int(3)]),                               // write
            (18, vec![Int(3), Str("abc"), Int(3), Int(5)]),                      // pwrite64
            (77, vec![Int(3), Int(7)]),                                          // ftruncate
            (83, vec![Str("/d"), Int(0o755)]),                                   // mkdir
            (82, vec![Str("/f"), Str("/d/g")]),                                  // rename
            (264, vec![Int(AT_FDCWD), Str("/d/g"), Int(AT_FDCWD), Str("/d/h")]), // renameat
            (76, vec![Str("/d/h"), Int(6)]),                                     // truncate
            (74, vec![Int(3)]),                                                  // fsync
            (75, vec![Int(3)]),                                                  // fdatasync
            (95, vec![Int(0)]),                                                  // umask -> 0o22
            (90, vec![Str("/d/h"), Int(0o600)]),                                 // chmod
            (2, vec![Str("/x"), Int(0o101), Int(0o644)]),                        // open -> 4
            (87, vec![Str("/x")]),                                               // unlink
            (84, vec![Str("/d")]),                                               // rmdir -> ENOTEMPTY
            (258, vec![Int(AT_FDCWD), Str("/e"), Int(0o700)]),                   // mkdirat
            (263, vec![Int(AT_FDCWD), Str("/e"), Int(0x200)]),                   // unlinkat(AT_REMOVEDIR)
            (316, vec![Int(AT_FDCWD), Str("/d/h"), Int(AT_FDCWD), Str("/d/h"), Int(1)]), // renameat2 -> EEXIST
            (268, vec![Int(AT_FDCWD), Str("/nope"), Int(0o600)]),                // fchmodat -> ENOENT
            (91, vec![Int(3), Int(0o640)]),                                      // fchmod
            (162, vec![]),                                                       // sync
            (87, vec![Str("/x")]),                                               // unlink -> ENOENT
        ];
        let want: [i64; 22] = [3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0o22, 0, 4, 0, -39, 0, 0, -17, -2, 0, 0, -2];
        let mut fe = X86Frontend::from_code(&program(&calls), BASE);
        run_functional(&mut fe, 10_000).unwrap();
        assert_eq!(fe.exit_code(), Some(0));
        let got: Vec<i64> = (0..want.len() as u64).map(|i| fe.mem.read_u64(BASE + 0xc00 + 8 * i) as i64).collect();
        assert_eq!(got, want);
        assert_eq!(fe.env.written_files(), [("/d/h".to_string(), b"abc\0\0a".to_vec())]);
        assert!(fe.env.unknown_syscalls().is_empty());
        let e = fe.env.fs().entry("/d/h").unwrap();
        assert_eq!(fe.env.fs().stat_entry(e).mode, 0o100640);
    }

    /// The time calls of x86-64 reach the simulated clock (none returns
    /// -ENOSYS): times, time, gettimeofday, sysinfo, clock_gettime.
    #[test]
    fn legacy_time_calls_map_to_the_generic_ones() {
        use Arg::*;
        // A 128-byte buffer for the structures the calls write.
        const BUF: &str = "................................................................................................................................";
        let calls = vec![
            (100, vec![Int(0)]),           // times(NULL) -> ticks
            (201, vec![Int(0)]),           // time(NULL) -> seconds
            (96, vec![Int(0), Int(0)]),    // gettimeofday(NULL, NULL)
            (99, vec![Str(BUF)]),          // sysinfo(buf)
            (228, vec![Int(1), Str(BUF)]), // clock_gettime(MONOTONIC, buf)
        ];
        let mut fe = X86Frontend::from_code(&program(&calls), BASE);
        run_functional(&mut fe, 10_000).unwrap();
        assert_eq!(fe.exit_code(), Some(0));
        let got: Vec<i64> = (0..5).map(|i| fe.mem.read_u64(BASE + 0xc00 + 8 * i) as i64).collect();
        assert_eq!(got, [0, 0, 0, 0, 0]);
        assert!(fe.env.unknown_syscalls().is_empty(), "{:?}", fe.env.unknown_syscalls());
    }
}
