//! Intel-syntax disassembler for decoded x86-64 instructions.

use super::decode::{Inst, MemRef, Op, Operand, Seg, SseMov, NO_REG};
use std::fmt::Write;

const R64: [&str; 16] =
    ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
const R32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d",
    "r15d",
];
const R16: [&str; 16] =
    ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"];
const R8: [&str; 20] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
    "ah", "ch", "dh", "bh",
];
const CC: [&str; 16] = ["o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g"];

fn reg(r: u8, sz: u8) -> &'static str {
    if r >= 16 {
        return R8[r as usize];
    }
    match sz {
        1 => R8[r as usize],
        2 => R16[r as usize],
        4 => R32[r as usize],
        _ => R64[r as usize],
    }
}

fn ptr(sz: u8) -> &'static str {
    match sz {
        1 => "byte ptr ",
        2 => "word ptr ",
        4 => "dword ptr ",
        8 => "qword ptr ",
        16 => "xmmword ptr ",
        10 => "tbyte ptr ",
        _ => "",
    }
}

fn mem(m: &MemRef, sz: u8) -> String {
    let mut s = String::from(ptr(sz));
    match m.seg {
        Seg::Fs => s.push_str("fs:"),
        Seg::Gs => s.push_str("gs:"),
        Seg::None => {}
    }
    s.push('[');
    // The 0x67 prefix selects 32-bit address registers.
    let names = if m.addr32 { &R32 } else { &R64 };
    let mut first = true;
    if m.base != NO_REG {
        s.push_str(names[m.base as usize]);
        first = false;
    }
    if m.index != NO_REG {
        if !first {
            s.push('+');
        }
        let _ = write!(s, "{}*{}", names[m.index as usize], m.scale);
        first = false;
    }
    if first {
        let _ = write!(s, "0x{:x}", m.disp as u64);
    } else if m.disp > 0 {
        let _ = write!(s, "+0x{:x}", m.disp);
    } else if m.disp < 0 {
        let _ = write!(s, "-0x{:x}", (m.disp as i128).unsigned_abs());
    }
    s.push(']');
    s
}

fn opnd(o: &Operand, sz: u8) -> String {
    match o {
        Operand::None => String::new(),
        Operand::Reg(r) => reg(*r, sz).to_string(),
        Operand::Xmm(x) => format!("xmm{x}"),
        Operand::Mem(m) => mem(m, sz),
        Operand::Imm(v) => {
            if *v < 0 && *v > -4096 {
                format!("-0x{:x}", -v)
            } else {
                format!("0x{:x}", (*v as u64) & if sz >= 8 { u64::MAX } else { (1u64 << (sz as u32 * 8)) - 1 })
            }
        }
    }
}

fn sfx(sz: u8) -> &'static str {
    match sz {
        1 => "b",
        2 => "w",
        4 => "d",
        _ => "q",
    }
}

pub fn format(i: &Inst, pc: u64) -> String {
    let sz = i.size;
    let two = |m: &str| -> String { format!("{m} {}, {}", opnd(&i.dst, sz), opnd(&i.src, sz)) };
    let one = |m: &str, o: &Operand| format!("{m} {}", opnd(o, sz));
    let rel = || -> u64 {
        match i.src {
            Operand::Imm(v) => pc.wrapping_add(i.len as u64).wrapping_add(v as u64),
            _ => 0,
        }
    };
    let rep = match i.rep {
        1 if matches!(i.op, Op::Cmps | Op::Scas) => "repe ",
        1 => "rep ",
        2 => "repne ",
        _ => "",
    };
    let lock = if i.lock { "lock " } else { "" };
    let body = match i.op {
        Op::Alu(k) => two(["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"][k as usize]),
        Op::Test => two("test"),
        // 63 /r without REX.W is movsxd r32, r/m32 (a plain 32-bit move).
        Op::Mov if i.size2 == 4 => format!("movsxd {}, {}", opnd(&i.dst, sz), opnd(&i.src, 4)),
        Op::Mov => two("mov"),
        Op::Movzx | Op::Movsx => {
            let m = if i.op == Op::Movzx {
                "movzx"
            } else if i.size2 == 4 {
                "movsxd"
            } else {
                "movsx"
            };
            format!("{m} {}, {}", opnd(&i.dst, sz), opnd(&i.src, i.size2))
        }
        Op::Lea => format!("lea {}, {}", opnd(&i.dst, sz), opnd(&i.src, 0)),
        Op::Inc => one("inc", &i.dst),
        Op::Dec => one("dec", &i.dst),
        Op::Neg => one("neg", &i.dst),
        Op::Not => one("not", &i.dst),
        Op::Mul => one("mul", &i.src),
        Op::Imul1 => one("imul", &i.src),
        Op::Imul => {
            if matches!(i.src2, Operand::Imm(_)) {
                format!("imul {}, {}, {}", opnd(&i.dst, sz), opnd(&i.src, sz), opnd(&i.src2, sz))
            } else {
                format!("imul {}, {}", opnd(&i.dst, sz), opnd(&i.src2, sz))
            }
        }
        Op::Div => one("div", &i.src),
        Op::Idiv => one("idiv", &i.src),
        Op::Shift(k) => format!(
            "{} {}, {}",
            ["rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"][k as usize],
            opnd(&i.dst, sz),
            opnd(&i.src, 1)
        ),
        Op::Shld | Op::Shrd => format!(
            "{} {}, {}, {}",
            if i.op == Op::Shld { "shld" } else { "shrd" },
            opnd(&i.dst, sz),
            opnd(&i.src, sz),
            opnd(&i.src2, 1)
        ),
        Op::Bt(k) => two(["bt", "bts", "btr", "btc"][k as usize]),
        Op::Bsf => two("bsf"),
        Op::Bsr => two("bsr"),
        Op::Tzcnt => two("tzcnt"),
        Op::Lzcnt => two("lzcnt"),
        Op::Popcnt => two("popcnt"),
        Op::Bswap => one("bswap", &i.dst),
        Op::Xchg => two("xchg"),
        Op::Cmpxchg => two("cmpxchg"),
        Op::Xadd => two("xadd"),
        Op::Cmov(c) => two(&format!("cmov{}", CC[c as usize])),
        Op::Setcc(c) => format!("set{} {}", CC[c as usize], opnd(&i.dst, 1)),
        Op::Jcc(c) => format!("j{} 0x{:x}", CC[c as usize], rel()),
        Op::Jrcxz => format!("jrcxz 0x{:x}", rel()),
        Op::Jmp => match i.src {
            Operand::Imm(_) => format!("jmp 0x{:x}", rel()),
            _ => format!("jmp {}", opnd(&i.src, 8)),
        },
        Op::Call => match i.src {
            Operand::Imm(_) => format!("call 0x{:x}", rel()),
            _ => format!("call {}", opnd(&i.src, 8)),
        },
        Op::Ret => match i.src {
            Operand::Imm(0) => "ret".into(),
            _ => format!("ret {}", opnd(&i.src, 2)),
        },
        Op::Push => format!("push {}", opnd(&i.src, 8)),
        Op::Pop => format!("pop {}", opnd(&i.dst, 8)),
        Op::Leave => "leave".into(),
        Op::Cbw => match sz {
            2 => "cbw".into(),
            4 => "cwde".into(),
            _ => "cdqe".into(),
        },
        Op::Cwd => match sz {
            2 => "cwd".into(),
            4 => "cdq".into(),
            _ => "cqo".into(),
        },
        Op::Nop => "nop".into(),
        Op::Syscall => "syscall".into(),
        Op::Cpuid => "cpuid".into(),
        Op::Rdtsc => "rdtsc".into(),
        Op::Ud2 => "ud2".into(),
        Op::Hlt => "hlt".into(),
        Op::Int3 => "int3".into(),
        Op::Movs => format!("movs{}", sfx(sz)),
        Op::Stos => format!("stos{}", sfx(sz)),
        Op::Lods => format!("lods{}", sfx(sz)),
        Op::Cmps => format!("cmps{}", sfx(sz)),
        Op::Scas => format!("scas{}", sfx(sz)),
        Op::Cld => "cld".into(),
        Op::Std => "std".into(),
        Op::Clc => "clc".into(),
        Op::Stc => "stc".into(),
        Op::Cmc => "cmc".into(),
        Op::Lahf => "lahf".into(),
        Op::Sahf => "sahf".into(),
        Op::Pushf => "pushfq".into(),
        Op::Popf => "popfq".into(),
        Op::SseMov(k) => {
            let (m, s) = match k {
                SseMov::Vec128(k) => (k.name(), 16),
                SseMov::Scalar(4) => ("movss", 4),
                SseMov::Scalar(_) => ("movsd", 8),
                SseMov::ToXmm(4) | SseMov::FromXmm(4) => ("movd", 4),
                SseMov::ToXmm(_) | SseMov::FromXmm(_) => ("movq", 8),
                SseMov::QLoad | SseMov::QStore => ("movq", 8),
                SseMov::Half { high: true, .. } => ("movhps", 8),
                SseMov::Half { high: false, .. } => ("movlps", 8),
            };
            format!("{m} {}, {}", opnd(&i.dst, s), opnd(&i.src, s))
        }
        Op::SseLogic(k) => {
            format!("{} {}, {}", ["andps", "andnps", "orps", "xorps"][k as usize], opnd(&i.dst, 16), opnd(&i.src, 16))
        }
        Op::SseArith { op, packed, dbl } => {
            let base = ["add", "mul", "sub", "div", "sqrt", "min", "max"][op as usize];
            let t = match (packed, dbl) {
                (true, true) => "pd",
                (true, false) => "ps",
                (false, true) => "sd",
                _ => "ss",
            };
            format!("{base}{t} {}, {}", opnd(&i.dst, sz), opnd(&i.src, sz))
        }
        Op::CvtSi2F { dbl } => {
            format!("cvtsi2{} {}, {}", if dbl { "sd" } else { "ss" }, opnd(&i.dst, 16), opnd(&i.src, i.size2))
        }
        Op::CvtF2Si { dbl, trunc } => format!(
            "cvt{}{}2si {}, {}",
            if trunc { "t" } else { "" },
            if dbl { "sd" } else { "ss" },
            opnd(&i.dst, sz),
            opnd(&i.src, i.size2)
        ),
        Op::CvtF2F { to_dbl } => {
            format!("{} {}, {}", if to_dbl { "cvtss2sd" } else { "cvtsd2ss" }, opnd(&i.dst, sz), opnd(&i.src, sz))
        }
        Op::Ucomi { dbl, signal } => {
            let u = if signal { "" } else { "u" };
            format!("{u}comis{} {}, {}", if dbl { "d" } else { "s" }, opnd(&i.dst, sz), opnd(&i.src, sz))
        }
        Op::Padd(l) => format!("padd{} {}, {}", sfx(l), opnd(&i.dst, 16), opnd(&i.src, 16)),
        Op::Psub(l) => format!("psub{} {}, {}", sfx(l), opnd(&i.dst, 16), opnd(&i.src, 16)),
        Op::Pcmpeq(l) => format!("pcmpeq{} {}, {}", sfx(l), opnd(&i.dst, 16), opnd(&i.src, 16)),
        Op::Punpck { lane, high } => {
            let n = match (lane, high) {
                (1, false) => "punpcklbw",
                (2, false) => "punpcklwd",
                (4, false) => "punpckldq",
                (8, false) => "punpcklqdq",
                (1, true) => "punpckhbw",
                (2, true) => "punpckhwd",
                (4, true) => "punpckhdq",
                _ => "punpckhqdq",
            };
            format!("{n} {}, {}", opnd(&i.dst, 16), opnd(&i.src, 16))
        }
        Op::Pshufd => format!("pshufd {}, {}, {}", opnd(&i.dst, 16), opnd(&i.src, 16), opnd(&i.src2, 1)),
        Op::Pshufw { high } => format!(
            "{} {}, {}, {}",
            if high { "pshufhw" } else { "pshuflw" },
            opnd(&i.dst, 16),
            opnd(&i.src, 16),
            opnd(&i.src2, 1)
        ),
        Op::Pshift { lane, kind } => {
            let n = match kind {
                0 => format!("psrl{}", sfx(lane)),
                1 => format!("psra{}", sfx(lane)),
                2 => format!("psll{}", sfx(lane)),
                3 => "psrldq".into(),
                _ => "pslldq".into(),
            };
            format!("{n} {}, {}", opnd(&i.dst, 16), opnd(&i.src, 16))
        }
        Op::Pcmpgt(l) => format!("pcmpgt{} {}, {}", sfx(l), opnd(&i.dst, 16), opnd(&i.src, 16)),
        Op::Pmuludq => format!("pmuludq {}, {}", opnd(&i.dst, 16), opnd(&i.src, 16)),
        Op::PInt(code) => format!("{} {}, {}", super::pint_name(code), opnd(&i.dst, 16), opnd(&i.src, 16)),
        Op::Shufp { dbl } => format!(
            "shufp{} {}, {}, {}",
            if dbl { "d" } else { "s" },
            opnd(&i.dst, 16),
            opnd(&i.src, 16),
            opnd(&i.src2, 1)
        ),
        Op::Cvtp(k) => format!(
            "{} {}, {}",
            ["cvtdq2pd", "cvttpd2dq", "cvtpd2dq", "cvtdq2ps", "cvttps2dq", "cvtps2dq", "cvtps2pd", "cvtpd2ps"]
                [k as usize],
            opnd(&i.dst, 16),
            // cvtdq2pd and cvtps2pd read a 64-bit memory operand.
            opnd(&i.src, if matches!(k, 0 | 6) { 8 } else { 16 })
        ),
        Op::Pmovmskb => format!("pmovmskb {}, {}", opnd(&i.dst, 4), opnd(&i.src, 16)),
        Op::Movmsk { dbl } => {
            format!("movmskp{} {}, {}", if dbl { "d" } else { "s" }, opnd(&i.dst, 4), opnd(&i.src, 16))
        }
        Op::Fence(k) => ["lfence", "mfence", "sfence"][(k as usize).saturating_sub(5).min(2)].into(),
        Op::Mxcsr { store: true } => one("stmxcsr", &i.dst),
        Op::Mxcsr { store: false } => one("ldmxcsr", &i.src),
        Op::SseCmp { packed, dbl } => {
            let pred = ["eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord"];
            let p = match i.src2 {
                Operand::Imm(v) => pred[(v & 7) as usize],
                _ => "",
            };
            let t = match (packed, dbl) {
                (true, true) => "pd",
                (true, false) => "ps",
                (false, true) => "sd",
                _ => "ss",
            };
            format!("cmp{p}{t} {}, {}", opnd(&i.dst, sz), opnd(&i.src, sz))
        }
        Op::Pinsrw => format!(
            "pinsrw {}, {}, {}",
            opnd(&i.dst, 16),
            opnd(&i.src, if i.src.is_mem() { 2 } else { 4 }),
            opnd(&i.src2, 1)
        ),
        Op::Pextrw => format!("pextrw {}, {}, {}", opnd(&i.dst, 4), opnd(&i.src, 16), opnd(&i.src2, 1)),
        Op::CmpxchgWide => one(if sz == 16 { "cmpxchg16b" } else { "cmpxchg8b" }, &i.dst),
        Op::X87 { esc, modrm } => {
            let m = i.src.mem().map(|m| mem(m, if sz > 10 { 0 } else { sz })).unwrap_or_default();
            super::x87::disasm(esc, modrm, &m)
        }
        Op::Fwait => "fwait".into(),
        Op::Fxsave { store } => {
            let name = if store { "fxsave" } else { "fxrstor" };
            let m = if store { &i.dst } else { &i.src };
            format!("{name}{} {}", if i.size2 == 8 { "64" } else { "" }, opnd(m, 0))
        }
    };
    format!("{lock}{rep}{body}")
}
