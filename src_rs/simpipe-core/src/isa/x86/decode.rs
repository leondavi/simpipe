//! x86-64 instruction decoder (64-bit long mode, user-level subset).

use crate::types::{SimError, SimResult};

pub const NO_REG: u8 = 0xff;

/// Segment override.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Seg {
    #[default]
    None,
    Fs,
    Gs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemRef {
    pub base: u8,
    pub index: u8,
    pub scale: u8,
    /// Displacement; for RIP-relative operands this is already the absolute address.
    pub disp: i64,
    pub seg: Seg,
    /// 0x67 prefix: 32-bit address computation.
    pub addr32: bool,
}

/// Operand. GPRs are 0..15; 16..19 are AH, CH, DH, BH.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    None,
    Reg(u8),
    Xmm(u8),
    Mem(MemRef),
    Imm(i64),
}

impl Operand {
    #[inline]
    pub fn is_mem(&self) -> bool {
        matches!(self, Operand::Mem(_))
    }
    #[inline]
    pub fn mem(&self) -> Option<&MemRef> {
        match self {
            Operand::Mem(m) => Some(m),
            _ => None,
        }
    }
}

/// Which full 128-bit move an `SseMov::Vec128` is: its mnemonic, and
/// whether a memory operand must be 16-byte aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mov128 {
    Ups,
    Upd,
    Aps,
    Apd,
    Dqu,
    Dqa,
    Ntps,
    Ntpd,
    Ntdq,
}

impl Mov128 {
    pub fn name(self) -> &'static str {
        match self {
            Mov128::Ups => "movups",
            Mov128::Upd => "movupd",
            Mov128::Aps => "movaps",
            Mov128::Apd => "movapd",
            Mov128::Dqu => "movdqu",
            Mov128::Dqa => "movdqa",
            Mov128::Ntps => "movntps",
            Mov128::Ntpd => "movntpd",
            Mov128::Ntdq => "movntdq",
        }
    }

    /// Only the unaligned moves accept any address.
    pub fn aligned(self) -> bool {
        !matches!(self, Mov128::Ups | Mov128::Upd | Mov128::Dqu)
    }
}

/// Does a memory operand of this (legacy SSE) instruction have to be
/// 16-byte aligned? It does for every 128-bit memory operand except those
/// of the unaligned moves; scalar and 64-bit operands (movss, movq, movlps,
/// cvtps2pd, ...) may be anywhere.
pub fn needs_m128_alignment(op: Op) -> bool {
    match op {
        Op::SseMov(SseMov::Vec128(k)) => k.aligned(),
        Op::SseArith { packed, .. } | Op::SseCmp { packed, .. } => packed,
        // cvtdq2pd and cvtps2pd read an m64.
        Op::Cvtp(k) => !matches!(k, 0 | 6),
        Op::SseLogic(_)
        | Op::Padd(_)
        | Op::Psub(_)
        | Op::Pcmpeq(_)
        | Op::Pcmpgt(_)
        | Op::Punpck { .. }
        | Op::Pshufd
        | Op::Pshufw { .. }
        | Op::Pshift { .. }
        | Op::Pmuludq
        | Op::PInt(_)
        | Op::Shufp { .. } => true,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SseMov {
    /// Full 128-bit move (movaps/movups/movapd/movupd/movdqa/movdqu and the
    /// non-temporal stores).
    Vec128(Mov128),
    /// movss/movsd: reg-reg merges low lane; load zeroes upper; store writes low.
    Scalar(u8),
    /// movd/movq gpr/mem -> xmm (zero-extend).
    ToXmm(u8),
    /// movd/movq xmm -> gpr/mem.
    FromXmm(u8),
    /// movq xmm, xmm/m64 (zero upper).
    QLoad,
    /// movq xmm/m64, xmm.
    QStore,
    /// movlps/movlpd/movhps/movhpd load/store, movlhps/movhlps.
    Half { high: bool, store: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// 0 add 1 or 2 adc 3 sbb 4 and 5 sub 6 xor 7 cmp
    Alu(u8),
    Test,
    Mov,
    Movzx,
    Movsx,
    Lea,
    Inc,
    Dec,
    Neg,
    Not,
    Mul,
    Imul1,
    /// dst = src * src2
    Imul,
    Div,
    Idiv,
    /// 0 rol 1 ror 2 rcl 3 rcr 4 shl 5 shr 6 sal 7 sar
    Shift(u8),
    Shld,
    Shrd,
    /// 0 bt 1 bts 2 btr 3 btc
    Bt(u8),
    Bsf,
    Bsr,
    Tzcnt,
    Lzcnt,
    Popcnt,
    Bswap,
    Xchg,
    Cmpxchg,
    Xadd,
    Cmov(u8),
    Setcc(u8),
    Jcc(u8),
    Jrcxz,
    Jmp,
    Call,
    Ret,
    Push,
    Pop,
    Leave,
    /// cbw/cwde/cdqe
    Cbw,
    /// cwd/cdq/cqo
    Cwd,
    Nop,
    Syscall,
    Cpuid,
    Rdtsc,
    Ud2,
    Hlt,
    Movs,
    Stos,
    Lods,
    Cmps,
    Scas,
    Cld,
    Std,
    Clc,
    Stc,
    Cmc,
    Lahf,
    Sahf,
    Pushf,
    Popf,
    SseMov(SseMov),
    /// 0 and 1 andn 2 or 3 xor
    SseLogic(u8),
    /// op: 0 add 1 mul 2 sub 3 div 4 sqrt 5 min 6 max
    SseArith {
        op: u8,
        packed: bool,
        dbl: bool,
    },
    /// cvtsi2ss/sd: dbl = target is double
    CvtSi2F {
        dbl: bool,
    },
    /// cvt(t)ss/sd2si
    CvtF2Si {
        dbl: bool,
        trunc: bool,
    },
    /// cvtss2sd (to_dbl) / cvtsd2ss
    CvtF2F {
        to_dbl: bool,
    },
    /// ucomiss/ucomisd (signal=false) / comiss/comisd (signal=true)
    Ucomi {
        dbl: bool,
        signal: bool,
    },
    /// lane bytes: 1,2,4,8
    Padd(u8),
    Psub(u8),
    Pcmpeq(u8),
    /// punpckl{bw,wd,dq,qdq} (lane bytes), high=false
    Punpck {
        lane: u8,
        high: bool,
    },
    Pshufd,
    /// pshuflw (high=false) / pshufhw (high=true)
    Pshufw {
        high: bool,
    },
    /// Packed shift: kind 0 srl 1 sra 2 sll 3 srldq(bytes) 4 slldq(bytes); count in `src`.
    Pshift {
        lane: u8,
        kind: u8,
    },
    Pcmpgt(u8),
    Pmuludq,
    /// Other SSE2 packed-integer binary ops, identified by their 66 0F opcode
    /// (packs, multiplies, min/max, averages, saturating add/sub, psadbw).
    PInt(u8),
    /// shufps / shufpd
    Shufp {
        dbl: bool,
    },
    /// 0 cvtdq2pd 1 cvttpd2dq 2 cvtpd2dq 3 cvtdq2ps 4 cvttps2dq 5 cvtps2dq 6 cvtps2pd 7 cvtpd2ps
    Cvtp(u8),
    Pmovmskb,
    Movmsk {
        dbl: bool,
    },
    /// lfence (5) / mfence (6) / sfence (7): the 0F AE /reg number.
    Fence(u8),
    /// ldmxcsr (store=false) / stmxcsr (store=true) m32.
    Mxcsr {
        store: bool,
    },
    /// cmpps/cmppd/cmpss/cmpsd with the predicate (0..7) in `src2`.
    SseCmp {
        packed: bool,
        dbl: bool,
    },
    /// pinsrw xmm, r32/m16, imm8
    Pinsrw,
    /// pextrw r32, xmm, imm8
    Pextrw,
    /// cmpxchg8b m64 (size 8) / cmpxchg16b m128 (size 16)
    CmpxchgWide,
    /// x87 instruction: escape opcode 0xd8 + `esc` and its ModRM byte. A
    /// memory operand (in `src`, size in `size`) is present when the ModRM
    /// mod field is not 3.
    X87 {
        esc: u8,
        modrm: u8,
    },
    /// fwait (0x9b).
    Fwait,
    /// fxsave (store=true) / fxrstor m512.
    Fxsave {
        store: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub len: u8,
    /// Operand size in bytes (1, 2, 4, 8, 16 for vector).
    pub size: u8,
    /// Source size for movzx/movsx/cvt and similar; for the string
    /// instructions and jrcxz, the address size (4: a 0x67 prefix selects
    /// ECX/ESI/EDI, 0: RCX/RSI/RDI).
    pub size2: u8,
    pub dst: Operand,
    pub src: Operand,
    pub src2: Operand,
    /// 0 none, 1 rep/repe (F3), 2 repne (F2)
    pub rep: u8,
    pub lock: bool,
}

impl Inst {
    fn new(op: Op) -> Self {
        Inst {
            op,
            len: 0,
            size: 4,
            size2: 0,
            dst: Operand::None,
            src: Operand::None,
            src2: Operand::None,
            rep: 0,
            lock: false,
        }
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
    pc: u64,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn u8(&mut self) -> SimResult<u8> {
        let v = *self.b.get(self.p).ok_or(SimError::IllegalInstruction { pc: self.pc, raw: 0 })?;
        self.p += 1;
        Ok(v)
    }
    #[inline]
    fn i8(&mut self) -> SimResult<i64> {
        Ok(self.u8()? as i8 as i64)
    }
    #[inline]
    fn i16(&mut self) -> SimResult<i64> {
        let lo = self.u8()? as u16;
        let hi = self.u8()? as u16;
        Ok((lo | hi << 8) as i16 as i64)
    }
    #[inline]
    fn i32(&mut self) -> SimResult<i64> {
        let mut v = 0u32;
        for i in 0..4 {
            v |= (self.u8()? as u32) << (8 * i);
        }
        Ok(v as i32 as i64)
    }
    #[inline]
    fn i64(&mut self) -> SimResult<i64> {
        let mut v = 0u64;
        for i in 0..8 {
            v |= (self.u8()? as u64) << (8 * i);
        }
        Ok(v as i64)
    }
}

struct Prefix {
    opsize: bool,
    addr32: bool,
    rep: u8,
    lock: bool,
    seg: Seg,
    rex: u8,
}

impl Prefix {
    #[inline]
    fn w(&self) -> bool {
        self.rex & 8 != 0
    }
    #[inline]
    fn r(&self) -> u8 {
        (self.rex & 4) << 1
    }
    #[inline]
    fn x(&self) -> u8 {
        (self.rex & 2) << 2
    }
    #[inline]
    fn b(&self) -> u8 {
        (self.rex & 1) << 3
    }
}

struct ModRm {
    reg: u8,
    rm_op: Operand,
    /// Raw reg field without REX (for group opcodes).
    ext: u8,
    rip_rel: bool,
}

/// Decode a byte-register number given REX presence.
#[inline]
fn reg8(r: u8, has_rex: bool) -> u8 {
    if !has_rex && (4..8).contains(&r) {
        16 + (r - 4)
    } else {
        r
    }
}

fn modrm(c: &mut Cursor, pf: &Prefix, byte_regs: bool) -> SimResult<ModRm> {
    let m = c.u8()?;
    let md = m >> 6;
    let ext = (m >> 3) & 7;
    let reg = ext | pf.r();
    let rm = m & 7;
    let has_rex = pf.rex != 0;
    if md == 3 {
        let r = rm | pf.b();
        let rm_op = if byte_regs { Operand::Reg(reg8(r, has_rex)) } else { Operand::Reg(r) };
        return Ok(ModRm { reg, rm_op, ext, rip_rel: false });
    }
    let mut mr = MemRef { base: NO_REG, index: NO_REG, scale: 1, disp: 0, seg: pf.seg, addr32: pf.addr32 };
    let mut rip_rel = false;
    if rm == 4 {
        let sib = c.u8()?;
        let scale = 1u8 << (sib >> 6);
        let idx = ((sib >> 3) & 7) | pf.x();
        let base = sib & 7;
        if idx != 4 {
            mr.index = idx;
            mr.scale = scale;
        }
        if base == 5 && md == 0 {
            mr.disp = c.i32()?;
        } else {
            mr.base = base | pf.b();
        }
    } else if rm == 5 && md == 0 {
        mr.disp = c.i32()?;
        rip_rel = true;
    } else {
        mr.base = rm | pf.b();
    }
    match md {
        1 => mr.disp = mr.disp.wrapping_add(c.i8()?),
        2 => mr.disp = mr.disp.wrapping_add(c.i32()?),
        _ => {}
    }
    Ok(ModRm { reg, rm_op: Operand::Mem(mr), ext, rip_rel })
}

#[inline]
fn imm_z(c: &mut Cursor, size: u8) -> SimResult<i64> {
    if size == 2 {
        c.i16()
    } else {
        c.i32()
    }
}

fn ud(pc: u64, b: &[u8]) -> SimError {
    let mut raw = 0u64;
    for (i, &x) in b.iter().take(8).enumerate() {
        raw |= (x as u64) << (8 * i);
    }
    SimError::IllegalInstruction { pc, raw }
}

fn unsupported(pc: u64, what: String) -> SimError {
    SimError::Unsupported { pc, what }
}

/// Decode one instruction from `bytes` (at least 15 bytes recommended) located at `pc`.
pub fn decode(bytes: &[u8], pc: u64) -> SimResult<Inst> {
    let mut c = Cursor { b: bytes, p: 0, pc };
    let mut pf = Prefix { opsize: false, addr32: false, rep: 0, lock: false, seg: Seg::None, rex: 0 };
    let mut op;
    loop {
        op = c.u8()?;
        match op {
            0x66 => pf.opsize = true,
            0x67 => pf.addr32 = true,
            0xf2 => pf.rep = 2,
            0xf3 => pf.rep = 1,
            0xf0 => pf.lock = true,
            // CS/SS/DS/ES overrides are null in 64-bit mode; the last segment prefix wins.
            0x2e | 0x36 | 0x3e | 0x26 => pf.seg = Seg::None,
            0x64 => pf.seg = Seg::Fs,
            0x65 => pf.seg = Seg::Gs,
            // REX: only the one immediately before the opcode counts.
            0x40..=0x4f => pf.rex = op,
            _ => break,
        }
        if !(0x40..=0x4f).contains(&op) {
            // A REX prefix followed by a legacy prefix is ignored.
            pf.rex = 0;
        }
        if c.p >= 15 {
            return Err(ud(pc, bytes));
        }
    }
    let has_rex = pf.rex != 0;
    let vsize: u8 = if pf.w() {
        8
    } else if pf.opsize {
        2
    } else {
        4
    };
    let mut rip_rel = false;
    let mut i;

    macro_rules! ev_gv {
        ($opk:expr, $size:expr, $reverse:expr) => {{
            let byte = $size == 1;
            let m = modrm(&mut c, &pf, byte)?;
            rip_rel = m.rip_rel;
            let g = if byte { Operand::Reg(reg8(m.reg, has_rex)) } else { Operand::Reg(m.reg) };
            let mut x = Inst::new($opk);
            x.size = $size;
            if $reverse {
                x.dst = g;
                x.src = m.rm_op;
            } else {
                x.dst = m.rm_op;
                x.src = g;
            }
            x
        }};
    }

    match op {
        0x0f => {
            let op2 = c.u8()?;
            i = decode_0f(&mut c, &pf, op2, vsize, &mut rip_rel, pc, bytes)?;
        }
        0x00..=0x3f if op & 7 < 6 && ![0x26, 0x2e, 0x36, 0x3e].contains(&op) => {
            let alu = op >> 3;
            i = match op & 7 {
                0 => ev_gv!(Op::Alu(alu), 1, false),
                1 => ev_gv!(Op::Alu(alu), vsize, false),
                2 => ev_gv!(Op::Alu(alu), 1, true),
                3 => ev_gv!(Op::Alu(alu), vsize, true),
                4 => {
                    let mut x = Inst::new(Op::Alu(alu));
                    x.size = 1;
                    x.dst = Operand::Reg(0);
                    x.src = Operand::Imm(c.i8()?);
                    x
                }
                _ => {
                    let mut x = Inst::new(Op::Alu(alu));
                    x.size = vsize;
                    x.dst = Operand::Reg(0);
                    x.src = Operand::Imm(imm_z(&mut c, vsize)?);
                    x
                }
            };
        }
        0x50..=0x57 => {
            i = Inst::new(Op::Push);
            i.size = 8;
            i.src = Operand::Reg((op & 7) | pf.b());
        }
        0x58..=0x5f => {
            i = Inst::new(Op::Pop);
            i.size = 8;
            i.dst = Operand::Reg((op & 7) | pf.b());
        }
        0x63 => {
            let m = modrm(&mut c, &pf, false)?;
            rip_rel = m.rip_rel;
            i = Inst::new(if pf.w() { Op::Movsx } else { Op::Mov });
            i.size = vsize;
            i.size2 = 4;
            i.dst = Operand::Reg(m.reg);
            i.src = m.rm_op;
        }
        0x68 => {
            i = Inst::new(Op::Push);
            i.size = 8;
            i.src = Operand::Imm(c.i32()?);
        }
        0x6a => {
            i = Inst::new(Op::Push);
            i.size = 8;
            i.src = Operand::Imm(c.i8()?);
        }
        0x69 | 0x6b => {
            let m = modrm(&mut c, &pf, false)?;
            rip_rel = m.rip_rel;
            i = Inst::new(Op::Imul);
            i.size = vsize;
            i.dst = Operand::Reg(m.reg);
            i.src = m.rm_op;
            i.src2 = Operand::Imm(if op == 0x6b { c.i8()? } else { imm_z(&mut c, vsize)? });
        }
        0x70..=0x7f => {
            i = Inst::new(Op::Jcc(op & 0xf));
            i.size = 8;
            i.src = Operand::Imm(c.i8()?);
        }
        0x80 | 0x81 | 0x83 => {
            let size = if op == 0x80 { 1 } else { vsize };
            let m = modrm(&mut c, &pf, size == 1)?;
            rip_rel = m.rip_rel;
            i = Inst::new(Op::Alu(m.ext));
            i.size = size;
            i.dst = m.rm_op;
            i.src = Operand::Imm(match op {
                0x81 => imm_z(&mut c, vsize)?,
                _ => c.i8()?,
            });
        }
        0x84 => i = ev_gv!(Op::Test, 1, false),
        0x85 => i = ev_gv!(Op::Test, vsize, false),
        0x86 => i = ev_gv!(Op::Xchg, 1, false),
        0x87 => i = ev_gv!(Op::Xchg, vsize, false),
        0x88 => i = ev_gv!(Op::Mov, 1, false),
        0x89 => i = ev_gv!(Op::Mov, vsize, false),
        0x8a => i = ev_gv!(Op::Mov, 1, true),
        0x8b => i = ev_gv!(Op::Mov, vsize, true),
        0x8d => {
            i = ev_gv!(Op::Lea, vsize, true);
            if !i.src.is_mem() {
                return Err(ud(pc, bytes));
            }
        }
        0x8f => {
            let m = modrm(&mut c, &pf, false)?;
            rip_rel = m.rip_rel;
            if m.ext != 0 {
                // 8F /1-/7 is the AMD XOP escape, not POP.
                return Err(ud(pc, bytes));
            }
            i = Inst::new(Op::Pop);
            i.size = 8;
            i.dst = m.rm_op;
        }
        0x90 if pf.b() == 0 => {
            i = Inst::new(Op::Nop);
        }
        0x90..=0x97 => {
            i = Inst::new(Op::Xchg);
            i.size = vsize;
            i.dst = Operand::Reg((op & 7) | pf.b());
            i.src = Operand::Reg(0);
        }
        0x98 => {
            i = Inst::new(Op::Cbw);
            i.size = vsize;
        }
        0x99 => {
            i = Inst::new(Op::Cwd);
            i.size = vsize;
        }
        0xa0..=0xa3 => {
            // mov al/eAX, moffs and mov moffs, al/eAX: a 64-bit absolute address.
            let addr = if pf.addr32 { c.i32()? as u32 as i64 } else { c.i64()? };
            let mr = MemRef { base: NO_REG, index: NO_REG, scale: 1, disp: addr, seg: pf.seg, addr32: pf.addr32 };
            i = Inst::new(Op::Mov);
            i.size = if op & 1 == 0 { 1 } else { vsize };
            if op < 0xa2 {
                i.dst = Operand::Reg(0);
                i.src = Operand::Mem(mr);
            } else {
                i.dst = Operand::Mem(mr);
                i.src = Operand::Reg(0);
            }
        }
        0x9c => i = Inst::new(Op::Pushf),
        0x9d => i = Inst::new(Op::Popf),
        0x9e => i = Inst::new(Op::Sahf),
        0x9f => i = Inst::new(Op::Lahf),
        0xa4..=0xa7 | 0xaa..=0xaf => {
            let kind = match op & 0xfe {
                0xa4 => Op::Movs,
                0xa6 => Op::Cmps,
                0xaa => Op::Stos,
                0xac => Op::Lods,
                _ => Op::Scas,
            };
            i = Inst::new(kind);
            i.size = if op & 1 == 0 { 1 } else { vsize };
            i.rep = pf.rep;
            i.size2 = if pf.addr32 { 4 } else { 0 };
        }
        0xa8 => {
            i = Inst::new(Op::Test);
            i.size = 1;
            i.dst = Operand::Reg(0);
            i.src = Operand::Imm(c.i8()?);
        }
        0xa9 => {
            i = Inst::new(Op::Test);
            i.size = vsize;
            i.dst = Operand::Reg(0);
            i.src = Operand::Imm(imm_z(&mut c, vsize)?);
        }
        0xb0..=0xb7 => {
            i = Inst::new(Op::Mov);
            i.size = 1;
            i.dst = Operand::Reg(reg8((op & 7) | pf.b(), has_rex));
            i.src = Operand::Imm(c.i8()?);
        }
        0xb8..=0xbf => {
            i = Inst::new(Op::Mov);
            i.size = vsize;
            i.dst = Operand::Reg((op & 7) | pf.b());
            i.src = Operand::Imm(match vsize {
                8 => c.i64()?,
                2 => c.i16()?,
                _ => c.i32()? as u32 as i64,
            });
        }
        0xc0 | 0xc1 | 0xd0..=0xd3 => {
            let size = if op & 1 == 0 { 1 } else { vsize };
            let m = modrm(&mut c, &pf, size == 1)?;
            rip_rel = m.rip_rel;
            i = Inst::new(Op::Shift(m.ext));
            i.size = size;
            i.dst = m.rm_op;
            i.src = match op {
                0xc0 | 0xc1 => Operand::Imm(c.u8()? as i64),
                0xd0 | 0xd1 => Operand::Imm(1),
                _ => Operand::Reg(1),
            };
        }
        0xc2 => {
            i = Inst::new(Op::Ret);
            i.size = 8;
            i.src = Operand::Imm(c.i16()? as u16 as i64);
        }
        0xc3 => {
            i = Inst::new(Op::Ret);
            i.size = 8;
            i.src = Operand::Imm(0);
        }
        0xc6 | 0xc7 => {
            let size = if op == 0xc6 { 1 } else { vsize };
            let m = modrm(&mut c, &pf, size == 1)?;
            rip_rel = m.rip_rel;
            if m.ext != 0 {
                return Err(ud(pc, bytes));
            }
            i = Inst::new(Op::Mov);
            i.size = size;
            i.dst = m.rm_op;
            i.src = Operand::Imm(if size == 1 { c.i8()? } else { imm_z(&mut c, vsize)? });
        }
        0xc9 => {
            i = Inst::new(Op::Leave);
            i.size = 8;
        }
        0xcc => return Err(unsupported(pc, "int3".into())),
        0xe3 => {
            i = Inst::new(Op::Jrcxz);
            i.size = 8;
            i.size2 = if pf.addr32 { 4 } else { 0 };
            i.src = Operand::Imm(c.i8()?);
        }
        0xe8 => {
            i = Inst::new(Op::Call);
            i.size = 8;
            i.src = Operand::Imm(c.i32()?);
        }
        0xe9 => {
            i = Inst::new(Op::Jmp);
            i.size = 8;
            i.src = Operand::Imm(c.i32()?);
        }
        0xeb => {
            i = Inst::new(Op::Jmp);
            i.size = 8;
            i.src = Operand::Imm(c.i8()?);
        }
        0xf4 => i = Inst::new(Op::Hlt),
        0xf5 => i = Inst::new(Op::Cmc),
        0xf8 => i = Inst::new(Op::Clc),
        0xf9 => i = Inst::new(Op::Stc),
        0xfc => i = Inst::new(Op::Cld),
        0xfd => i = Inst::new(Op::Std),
        0xf6 | 0xf7 => {
            let size = if op == 0xf6 { 1 } else { vsize };
            let m = modrm(&mut c, &pf, size == 1)?;
            rip_rel = m.rip_rel;
            let k = match m.ext {
                0 | 1 => Op::Test,
                2 => Op::Not,
                3 => Op::Neg,
                4 => Op::Mul,
                5 => Op::Imul1,
                6 => Op::Div,
                _ => Op::Idiv,
            };
            i = Inst::new(k);
            i.size = size;
            if k == Op::Test {
                i.dst = m.rm_op;
                i.src = Operand::Imm(if size == 1 { c.i8()? } else { imm_z(&mut c, vsize)? });
            } else if matches!(k, Op::Not | Op::Neg) {
                i.dst = m.rm_op;
            } else {
                i.src = m.rm_op;
            }
        }
        0xfe | 0xff => {
            let size = if op == 0xfe { 1 } else { vsize };
            let m = modrm(&mut c, &pf, size == 1)?;
            rip_rel = m.rip_rel;
            match (op, m.ext) {
                (_, 0) | (_, 1) => {
                    i = Inst::new(if m.ext == 0 { Op::Inc } else { Op::Dec });
                    i.size = size;
                    i.dst = m.rm_op;
                }
                (0xff, 2) => {
                    i = Inst::new(Op::Call);
                    i.size = 8;
                    i.src = m.rm_op;
                }
                (0xff, 4) => {
                    i = Inst::new(Op::Jmp);
                    i.size = 8;
                    i.src = m.rm_op;
                }
                (0xff, 6) => {
                    i = Inst::new(Op::Push);
                    i.size = 8;
                    i.src = m.rm_op;
                }
                _ => return Err(unsupported(pc, format!("opcode {op:#04x} /{}", m.ext))),
            }
        }
        0x9b => i = Inst::new(Op::Fwait),
        0xd8..=0xdf => {
            let raw = *c.b.get(c.p).ok_or(SimError::IllegalInstruction { pc, raw: 0 })?;
            let esc = op - 0xd8;
            i = Inst::new(Op::X87 { esc, modrm: raw });
            let size = super::x87::operand_size(esc, raw, pf.opsize).map_err(|e| match e {
                None => ud(pc, bytes),
                Some(what) => unsupported(pc, format!("x87 {what}")),
            })?;
            if raw >> 6 == 3 {
                c.p += 1;
                i.size = 0;
            } else {
                let m = modrm(&mut c, &pf, false)?;
                rip_rel = m.rip_rel;
                i.src = m.rm_op;
                i.size = size;
            }
        }
        _ => return Err(unsupported(pc, format!("opcode {op:#04x}"))),
    }
    if pf.opsize && matches!(i.op, Op::Push | Op::Pop | Op::Pushf | Op::Popf) {
        // 16-bit stack operations (66 prefix) are not modelled.
        return Err(unsupported(pc, "16-bit push/pop".into()));
    }
    // The architectural limit: a longer instruction faults (#GP) and does
    // not execute.
    if c.p > 15 {
        return Err(ud(pc, bytes));
    }
    i.len = c.p as u8;
    i.lock = pf.lock;
    // LOCK is only valid on read-modify-write instructions with a memory
    // destination; anything else raises #UD.
    if pf.lock {
        let lockable = match i.op {
            Op::Alu(k) => k != 7,
            Op::Inc | Op::Dec | Op::Not | Op::Neg | Op::Xchg | Op::Cmpxchg | Op::Xadd | Op::CmpxchgWide => true,
            Op::Bt(k) => k != 0,
            _ => false,
        };
        if !lockable || !i.dst.is_mem() {
            return Err(ud(pc, bytes));
        }
    }
    if rip_rel {
        let next = pc.wrapping_add(i.len as u64) as i64;
        for o in [&mut i.dst, &mut i.src, &mut i.src2] {
            if let Operand::Mem(m) = o {
                if m.base == NO_REG && m.index == NO_REG {
                    m.disp = m.disp.wrapping_add(next);
                }
            }
        }
    }
    Ok(i)
}

fn decode_0f(
    c: &mut Cursor,
    pf: &Prefix,
    op: u8,
    vsize: u8,
    rip_rel: &mut bool,
    pc: u64,
    bytes: &[u8],
) -> SimResult<Inst> {
    let has_rex = pf.rex != 0;
    let mut i;
    // Helper: xmm reg, xmm/mem.
    macro_rules! x_xm {
        ($opk:expr, $size:expr) => {{
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            let mut x = Inst::new($opk);
            x.size = $size;
            x.dst = Operand::Xmm(m.reg);
            x.src = match m.rm_op {
                Operand::Reg(r) => Operand::Xmm(r),
                o => o,
            };
            x
        }};
    }
    match op {
        0x05 => i = Inst::new(Op::Syscall),
        0x0b => i = Inst::new(Op::Ud2),
        // prefetch*, hint nops, endbr64 (F3 0F 1E FA) all decode as nop.
        0x0d | 0x18..=0x1f => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(Op::Nop);
            let _ = m;
        }
        0x10 | 0x11 => {
            let kind = match pf.rep {
                1 => SseMov::Scalar(4),
                2 => SseMov::Scalar(8),
                _ => SseMov::Vec128(if pf.opsize { Mov128::Upd } else { Mov128::Ups }),
            };
            i = x_xm!(Op::SseMov(kind), 16);
            if op == 0x11 {
                std::mem::swap(&mut i.dst, &mut i.src);
            }
        }
        0x12 | 0x13 | 0x16 | 0x17 => {
            if pf.rep != 0 {
                return Err(unsupported(pc, "SSE3 movddup/movsldup/movshdup".into()));
            }
            let high = op >= 0x16;
            let store = op & 1 == 1;
            i = x_xm!(Op::SseMov(SseMov::Half { high, store }), 8);
            // Register forms exist only as movhlps/movlhps (0F 12/16, no 66 prefix).
            if !i.src.is_mem() && (store || pf.opsize) {
                return Err(ud(pc, bytes));
            }
            if store {
                std::mem::swap(&mut i.dst, &mut i.src);
            }
        }
        0x28 | 0x29 => {
            i = x_xm!(Op::SseMov(SseMov::Vec128(if pf.opsize { Mov128::Apd } else { Mov128::Aps })), 16);
            if op == 0x29 {
                std::mem::swap(&mut i.dst, &mut i.src);
            }
        }
        0x2a => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(Op::CvtSi2F { dbl: pf.rep == 2 });
            i.size = 16;
            i.size2 = if pf.w() { 8 } else { 4 };
            i.dst = Operand::Xmm(m.reg);
            i.src = m.rm_op;
            if pf.rep == 0 {
                return Err(unsupported(pc, "cvtpi2ps".into()));
            }
        }
        0x2c | 0x2d => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            if pf.rep == 0 {
                return Err(unsupported(pc, "cvtps2pi".into()));
            }
            i = Inst::new(Op::CvtF2Si { dbl: pf.rep == 2, trunc: op == 0x2c });
            i.size = if pf.w() { 8 } else { 4 };
            i.dst = Operand::Reg(m.reg);
            i.src = match m.rm_op {
                Operand::Reg(r) => Operand::Xmm(r),
                o => o,
            };
            i.size2 = if pf.rep == 2 { 8 } else { 4 };
        }
        0x2e | 0x2f => {
            i = x_xm!(Op::Ucomi { dbl: pf.opsize, signal: op == 0x2f }, if pf.opsize { 8 } else { 4 });
        }
        0x31 => i = Inst::new(Op::Rdtsc),
        0xa2 => i = Inst::new(Op::Cpuid),
        0x40..=0x4f => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(Op::Cmov(op & 0xf));
            i.size = vsize;
            i.dst = Operand::Reg(m.reg);
            i.src = m.rm_op;
        }
        0x50 => {
            let m = modrm(c, pf, false)?;
            i = Inst::new(Op::Movmsk { dbl: pf.opsize });
            i.size = 4;
            i.dst = Operand::Reg(m.reg);
            i.src = match m.rm_op {
                Operand::Reg(r) => Operand::Xmm(r),
                _ => return Err(ud(pc, bytes)),
            };
        }
        0x51 | 0x58 | 0x59 | 0x5c..=0x5f => {
            let aop = match op {
                0x58 => 0,
                0x59 => 1,
                0x5c => 2,
                0x5e => 3,
                0x51 => 4,
                0x5d => 5,
                _ => 6,
            };
            let packed = pf.rep == 0;
            let dbl = if packed { pf.opsize } else { pf.rep == 2 };
            let sz = if packed {
                16
            } else if dbl {
                8
            } else {
                4
            };
            i = x_xm!(Op::SseArith { op: aop, packed, dbl }, sz);
        }
        0x54..=0x57 => {
            i = x_xm!(Op::SseLogic(op - 0x54), 16);
        }
        0x5a if pf.rep == 0 => {
            i = x_xm!(Op::Cvtp(if pf.opsize { 7 } else { 6 }), 16);
        }
        0x5a => {
            i = x_xm!(Op::CvtF2F { to_dbl: pf.rep == 1 }, if pf.rep == 1 { 4 } else { 8 });
        }
        0x60..=0x62 | 0x68..=0x6a | 0x6c | 0x6d => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx punpck".into()));
            }
            let (lane, high) = match op {
                0x60 => (1, false),
                0x61 => (2, false),
                0x62 => (4, false),
                0x68 => (1, true),
                0x69 => (2, true),
                0x6a => (4, true),
                0x6c => (8, false),
                _ => (8, true),
            };
            i = x_xm!(Op::Punpck { lane, high }, 16);
        }
        0x6e => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx movd".into()));
            }
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            let sz = if pf.w() { 8 } else { 4 };
            i = Inst::new(Op::SseMov(SseMov::ToXmm(sz)));
            i.size = sz;
            i.dst = Operand::Xmm(m.reg);
            i.src = m.rm_op;
        }
        0x7e => {
            if pf.rep == 1 {
                i = x_xm!(Op::SseMov(SseMov::QLoad), 8);
            } else if pf.opsize {
                let m = modrm(c, pf, false)?;
                *rip_rel = m.rip_rel;
                let sz = if pf.w() { 8 } else { 4 };
                i = Inst::new(Op::SseMov(SseMov::FromXmm(sz)));
                i.size = sz;
                i.dst = m.rm_op;
                i.src = Operand::Xmm(m.reg);
            } else {
                return Err(unsupported(pc, "mmx movd".into()));
            }
        }
        0x6f | 0x7f => {
            if !(pf.opsize || pf.rep == 1) {
                return Err(unsupported(pc, "mmx movq".into()));
            }
            i = x_xm!(Op::SseMov(SseMov::Vec128(if pf.rep == 1 { Mov128::Dqu } else { Mov128::Dqa })), 16);
            if op == 0x7f {
                std::mem::swap(&mut i.dst, &mut i.src);
            }
        }
        0x70 => {
            let k = match (pf.opsize, pf.rep) {
                (true, _) => Op::Pshufd,
                (false, 2) => Op::Pshufw { high: false },
                (false, 1) => Op::Pshufw { high: true },
                _ => return Err(unsupported(pc, "mmx pshufw".into())),
            };
            i = x_xm!(k, 16);
            i.src2 = Operand::Imm(c.u8()? as i64);
        }
        0x71..=0x73 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx shift".into()));
            }
            let m = modrm(c, pf, false)?;
            let r = match m.rm_op {
                Operand::Reg(r) => r,
                _ => return Err(ud(pc, bytes)),
            };
            let lane = 2u8 << (op - 0x71);
            let kind = match (op, m.ext) {
                (_, 2) => 0,
                (0x71 | 0x72, 4) => 1,
                (_, 6) => 2,
                (0x73, 3) => 3,
                (0x73, 7) => 4,
                _ => return Err(ud(pc, bytes)),
            };
            i = Inst::new(Op::Pshift { lane, kind });
            i.size = 16;
            i.dst = Operand::Xmm(r);
            i.src = Operand::Imm(c.u8()? as i64);
        }
        0xd1..=0xd3 | 0xe1 | 0xe2 | 0xf1..=0xf3 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx shift".into()));
            }
            let (lane, kind) = match op {
                0xd1 => (2, 0),
                0xd2 => (4, 0),
                0xd3 => (8, 0),
                0xe1 => (2, 1),
                0xe2 => (4, 1),
                0xf1 => (2, 2),
                0xf2 => (4, 2),
                _ => (8, 2),
            };
            i = x_xm!(Op::Pshift { lane, kind }, 16);
        }
        0x64..=0x66 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx pcmpgt".into()));
            }
            i = x_xm!(Op::Pcmpgt(1 << (op - 0x64)), 16);
        }
        0x63 | 0x67 | 0x6b | 0xd5 | 0xd8 | 0xd9 | 0xda | 0xdc | 0xdd | 0xde | 0xe0 | 0xe3 | 0xe4 | 0xe5 | 0xe8
        | 0xe9 | 0xea | 0xec | 0xed | 0xee | 0xf5 | 0xf6 => {
            if !pf.opsize {
                return Err(unsupported(pc, format!("mmx 0f {op:02x}")));
            }
            i = x_xm!(Op::PInt(op), 16);
        }
        0xf4 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx pmuludq".into()));
            }
            i = x_xm!(Op::Pmuludq, 16);
        }
        0x14 | 0x15 => {
            let lane = if pf.opsize { 8 } else { 4 };
            i = x_xm!(Op::Punpck { lane, high: op == 0x15 }, 16);
        }
        0xc6 => {
            i = x_xm!(Op::Shufp { dbl: pf.opsize }, 16);
            i.src2 = Operand::Imm(c.u8()? as i64);
        }
        0xc2 => {
            let packed = pf.rep == 0;
            let dbl = if packed { pf.opsize } else { pf.rep == 2 };
            let sz = if packed {
                16
            } else if dbl {
                8
            } else {
                4
            };
            i = x_xm!(Op::SseCmp { packed, dbl }, sz);
            let imm = c.u8()?;
            if imm > 7 {
                return Err(ud(pc, bytes)); // AVX-only predicates
            }
            i.src2 = Operand::Imm(imm as i64);
        }
        0xc4 | 0xc5 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx pinsrw/pextrw".into()));
            }
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            if op == 0xc4 {
                i = Inst::new(Op::Pinsrw);
                i.dst = Operand::Xmm(m.reg);
                i.src = m.rm_op;
            } else {
                i = Inst::new(Op::Pextrw);
                i.dst = Operand::Reg(m.reg);
                i.src = match m.rm_op {
                    Operand::Reg(r) => Operand::Xmm(r),
                    _ => return Err(ud(pc, bytes)),
                };
            }
            i.size = 2;
            i.src2 = Operand::Imm(c.u8()? as i64);
        }
        // Non-temporal stores (movntps/movntpd, movntdq, movnti): ordinary stores here.
        0x2b | 0xe7 | 0xc3 => {
            if op == 0xe7 && !pf.opsize {
                return Err(unsupported(pc, "mmx movntq".into()));
            }
            if op == 0xc3 && pf.opsize {
                return Err(ud(pc, bytes)); // movnti has no 16-bit form
            }
            if op == 0xc3 {
                let m = modrm(c, pf, false)?;
                *rip_rel = m.rip_rel;
                i = Inst::new(Op::Mov);
                i.size = vsize;
                i.dst = m.rm_op;
                i.src = Operand::Reg(m.reg);
            } else {
                let k = match (op, pf.opsize) {
                    (0xe7, _) => Mov128::Ntdq,
                    (_, true) => Mov128::Ntpd,
                    _ => Mov128::Ntps,
                };
                i = x_xm!(Op::SseMov(SseMov::Vec128(k)), 16);
                std::mem::swap(&mut i.dst, &mut i.src);
            }
            if !i.dst.is_mem() || pf.rep != 0 {
                return Err(ud(pc, bytes));
            }
        }
        0xc7 => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            if m.ext != 1 || !m.rm_op.is_mem() {
                return Err(unsupported(pc, format!("opcode 0f c7 /{}", m.ext)));
            }
            i = Inst::new(Op::CmpxchgWide);
            i.size = if pf.w() { 16 } else { 8 };
            i.dst = m.rm_op;
        }
        0xe6 => {
            let k = match (pf.opsize, pf.rep) {
                (_, 1) => 0,
                (true, _) => 1,
                (_, 2) => 2,
                _ => return Err(ud(pc, bytes)),
            };
            i = x_xm!(Op::Cvtp(k), 16);
        }
        0x5b => {
            let k = match (pf.opsize, pf.rep) {
                (true, _) => 5,
                (_, 1) => 4,
                (_, 0) => 3,
                _ => return Err(ud(pc, bytes)),
            };
            i = x_xm!(Op::Cvtp(k), 16);
        }
        0x74..=0x76 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx pcmpeq".into()));
            }
            i = x_xm!(Op::Pcmpeq(1 << (op - 0x74)), 16);
        }
        0x80..=0x8f => {
            i = Inst::new(Op::Jcc(op & 0xf));
            i.size = 8;
            i.src = Operand::Imm(c.i32()?);
        }
        0x90..=0x9f => {
            let m = modrm(c, pf, true)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(Op::Setcc(op & 0xf));
            i.size = 1;
            i.dst = m.rm_op;
        }
        0xa3 | 0xab | 0xb3 | 0xbb => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            let k = match op {
                0xa3 => 0,
                0xab => 1,
                0xb3 => 2,
                _ => 3,
            };
            i = Inst::new(Op::Bt(k));
            i.size = vsize;
            i.dst = m.rm_op;
            i.src = Operand::Reg(m.reg);
        }
        0xba => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            if m.ext < 4 {
                return Err(ud(pc, bytes));
            }
            i = Inst::new(Op::Bt(m.ext - 4));
            i.size = vsize;
            i.dst = m.rm_op;
            i.src = Operand::Imm(c.u8()? as i64);
        }
        0xa4 | 0xa5 | 0xac | 0xad => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(if op < 0xa8 { Op::Shld } else { Op::Shrd });
            i.size = vsize;
            i.dst = m.rm_op;
            i.src = Operand::Reg(m.reg);
            i.src2 = if op & 1 == 0 { Operand::Imm(c.u8()? as i64) } else { Operand::Reg(1) };
        }
        0xaf => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(Op::Imul);
            i.size = vsize;
            i.dst = Operand::Reg(m.reg);
            i.src = Operand::Reg(m.reg);
            i.src2 = m.rm_op;
        }
        0xb0 | 0xb1 | 0xc0 | 0xc1 => {
            let size = if op & 1 == 0 { 1 } else { vsize };
            let m = modrm(c, pf, size == 1)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(if op < 0xc0 { Op::Cmpxchg } else { Op::Xadd });
            i.size = size;
            i.dst = m.rm_op;
            i.src = if size == 1 { Operand::Reg(reg8(m.reg, has_rex)) } else { Operand::Reg(m.reg) };
        }
        0xb6 | 0xb7 | 0xbe | 0xbf => {
            let ssz = if op & 1 == 0 { 1 } else { 2 };
            let m = modrm(c, pf, ssz == 1)?;
            *rip_rel = m.rip_rel;
            i = Inst::new(if op < 0xb8 { Op::Movzx } else { Op::Movsx });
            i.size = vsize;
            i.size2 = ssz;
            i.dst = Operand::Reg(m.reg);
            i.src = m.rm_op;
        }
        0xb8 | 0xbc | 0xbd => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            let k = match (op, pf.rep == 1) {
                (0xb8, true) => Op::Popcnt,
                (0xb8, false) => return Err(unsupported(pc, "jmpe".into())),
                (0xbc, true) => Op::Tzcnt,
                (0xbc, false) => Op::Bsf,
                (_, true) => Op::Lzcnt,
                _ => Op::Bsr,
            };
            i = Inst::new(k);
            i.size = vsize;
            i.dst = Operand::Reg(m.reg);
            i.src = m.rm_op;
        }
        0xae => {
            let m = modrm(c, pf, false)?;
            *rip_rel = m.rip_rel;
            let reg_form = !m.rm_op.is_mem();
            match (reg_form, pf.rep, pf.opsize, m.ext) {
                (true, 0, false, 5..=7) => i = Inst::new(Op::Fence(m.ext)),
                (false, 0, false, 2 | 3) => {
                    i = Inst::new(Op::Mxcsr { store: m.ext == 3 });
                    i.size = 4;
                    if m.ext == 3 {
                        i.dst = m.rm_op;
                    } else {
                        i.src = m.rm_op;
                    }
                }
                // clflush / clflushopt: no architectural effect in this model.
                (false, 0, _, 7) => i = Inst::new(Op::Nop),
                (false, 0, false, 0 | 1) => {
                    i = Inst::new(Op::Fxsave { store: m.ext == 0 });
                    i.size = 0;
                    // fxsave64/fxrstor64 (REX.W) use 64-bit instruction and data pointers.
                    i.size2 = if pf.w() { 8 } else { 4 };
                    if m.ext == 0 {
                        i.dst = m.rm_op;
                    } else {
                        i.src = m.rm_op;
                    }
                }
                (false, 0, false, ext) => {
                    let what = ["fxsave", "fxrstor", "", "", "xsave", "xrstor", "xsaveopt", ""][ext as usize];
                    return Err(unsupported(pc, what.into()));
                }
                (true, 1, _, 0..=3) => return Err(unsupported(pc, "rd/wr fs/gs base".into())),
                _ => return Err(ud(pc, bytes)),
            }
        }
        0xc8..=0xcf => {
            i = Inst::new(Op::Bswap);
            i.size = vsize;
            i.dst = Operand::Reg((op & 7) | pf.b());
        }
        0xd4 | 0xfe | 0xfa | 0xfb | 0xfc | 0xfd | 0xf8 | 0xf9 => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx padd/psub".into()));
            }
            let k = match op {
                0xd4 => Op::Padd(8),
                0xfe => Op::Padd(4),
                0xfd => Op::Padd(2),
                0xfc => Op::Padd(1),
                0xfb => Op::Psub(8),
                0xfa => Op::Psub(4),
                0xf9 => Op::Psub(2),
                _ => Op::Psub(1),
            };
            i = x_xm!(k, 16);
        }
        0xd6 => {
            if !pf.opsize {
                return Err(unsupported(pc, "movq2dq/movdq2q".into()));
            }
            i = x_xm!(Op::SseMov(SseMov::QStore), 8);
            std::mem::swap(&mut i.dst, &mut i.src);
        }
        0xd7 => {
            let m = modrm(c, pf, false)?;
            i = Inst::new(Op::Pmovmskb);
            i.size = 4;
            i.dst = Operand::Reg(m.reg);
            i.src = match m.rm_op {
                Operand::Reg(r) => Operand::Xmm(r),
                _ => return Err(ud(pc, bytes)),
            };
            if !pf.opsize {
                return Err(unsupported(pc, "mmx pmovmskb".into()));
            }
        }
        0xdb | 0xdf | 0xeb | 0xef => {
            if !pf.opsize {
                return Err(unsupported(pc, "mmx logic".into()));
            }
            let k = match op {
                0xdb => 0,
                0xdf => 1,
                0xeb => 2,
                _ => 3,
            };
            i = x_xm!(Op::SseLogic(k), 16);
        }
        _ => return Err(unsupported(pc, format!("opcode 0f {op:02x}"))),
    }
    Ok(i)
}
