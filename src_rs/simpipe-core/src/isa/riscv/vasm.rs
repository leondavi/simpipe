//! Assembly syntax of the RISC-V vector instructions: encoding (for the
//! assembler) and disassembly, both driven by the OP-V table and the
//! load/store naming scheme of the RVV 1.0 specification.

use super::asm::{parse_freg, parse_xreg};
use super::decode::{Inst, Op};
use super::vector::{mem_name, MemFields};
use super::vtable::{VDef, Vm, NA, VOPS};
use super::{ABI_NAMES, FABI_NAMES};
use crate::types::{SimError, SimResult};

fn err(line: usize, msg: impl Into<String>) -> SimError {
    SimError::Asm(format!("line {line}: {}", msg.into()))
}

pub fn parse_vreg(s: &str) -> Option<u8> {
    let n: u8 = s.trim().strip_prefix('v')?.parse().ok()?;
    (n < 32).then_some(n)
}

fn vreg(s: &str, line: usize) -> SimResult<u8> {
    parse_vreg(s).ok_or_else(|| err(line, format!("expected vector register, got `{s}`")))
}
fn xreg(s: &str, line: usize) -> SimResult<u8> {
    parse_xreg(s).ok_or_else(|| err(line, format!("expected integer register, got `{s}`")))
}
fn freg(s: &str, line: usize) -> SimResult<u8> {
    parse_freg(s).ok_or_else(|| err(line, format!("expected FP register, got `{s}`")))
}

/// `(reg)` or `0(reg)`.
fn base_reg(s: &str, line: usize) -> SimResult<u8> {
    let s = s.trim();
    let inner = s
        .strip_suffix(')')
        .and_then(|t| t.rsplit_once('('))
        .filter(|(off, _)| off.trim().is_empty() || off.trim() == "0")
        .map(|(_, r)| r)
        .ok_or_else(|| err(line, format!("expected (register), got `{s}`")))?;
    xreg(inner, line)
}

/// Parse a vtype given as `e32, m4, ta, ma` tokens (or one number).
pub fn parse_vtype(toks: &[String], line: usize, ev: &dyn Fn(&str) -> SimResult<i64>) -> SimResult<u32> {
    if toks.len() == 1 && !toks[0].trim().starts_with('e') {
        return Ok(ev(&toks[0])? as u32);
    }
    let (mut sew, mut lmul, mut ta, mut ma) = (None, 0u32, 0u32, 0u32);
    for t in toks {
        match t.trim() {
            "e8" => sew = Some(0),
            "e16" => sew = Some(1),
            "e32" => sew = Some(2),
            "e64" => sew = Some(3),
            "m1" => lmul = 0,
            "m2" => lmul = 1,
            "m4" => lmul = 2,
            "m8" => lmul = 3,
            "mf8" => lmul = 5,
            "mf4" => lmul = 6,
            "mf2" => lmul = 7,
            "ta" => ta = 1,
            "tu" => ta = 0,
            "ma" => ma = 1,
            "mu" => ma = 0,
            o => return Err(err(line, format!("bad vtype field `{o}`"))),
        }
    }
    let sew = sew.ok_or_else(|| err(line, "vtype needs an element width (e8/e16/e32/e64)"))?;
    Ok((ma << 7) | (ta << 6) | (sew << 3) | lmul)
}

/// Format a vtype immediate as `e32, m4, ta, ma` (or a number if reserved).
pub fn fmt_vtype(v: u64) -> String {
    if v >> 8 != 0 || (v & 7) == 4 || (v >> 3) & 7 > 3 {
        return format!("0x{v:x}");
    }
    let lmul = ["m1", "m2", "m4", "m8", "?", "mf8", "mf4", "mf2"][(v & 7) as usize];
    let sew = 8 << ((v >> 3) & 7);
    let ta = if v & 0x40 != 0 { "ta" } else { "tu" };
    let ma = if v & 0x80 != 0 { "ma" } else { "mu" };
    format!("e{sew}, {lmul}, {ta}, {ma}")
}

/// Parsed load/store mnemonic: (store, mop, lumop, nf, width field).
fn parse_mem_mnemonic(m: &str) -> Option<(bool, u32, u32, u32, u32)> {
    let body = m.strip_suffix(".v")?;
    let (store, rest) =
        if let Some(r) = body.strip_prefix("vl") { (false, r) } else { (true, body.strip_prefix("vs")?) };
    let width = |e: &str| -> Option<u32> {
        Some(match e {
            "8" => 0,
            "16" => 5,
            "32" => 6,
            "64" => 7,
            _ => return None,
        })
    };
    if rest == "m" {
        return Some((store, 0, 11, 1, 0));
    }
    // Whole registers: vl<nr>re<eew>.v, vl<nr>r.v, vs<nr>r.v.
    if let Some((nr, e)) = rest.split_once("re").filter(|(n, _)| n.parse::<u32>().is_ok()) {
        let nr: u32 = nr.parse().ok()?;
        return (!store && matches!(nr, 1 | 2 | 4 | 8)).then_some((store, 0, 8, nr, width(e)?));
    }
    if let Some(nr) = rest.strip_suffix('r').and_then(|n| n.parse::<u32>().ok()) {
        return matches!(nr, 1 | 2 | 4 | 8).then_some((store, 0, 8, nr, 0));
    }
    let (rest, ff) = match rest.strip_suffix("ff") {
        Some(r) if !store => (r, true),
        _ => (rest, false),
    };
    let (kind, rest) = if let Some(r) = rest.strip_prefix("ux") {
        (1, r)
    } else if let Some(r) = rest.strip_prefix("ox") {
        (3, r)
    } else if let Some(r) = rest.strip_prefix("s").filter(|r| r.starts_with('e') || r.starts_with("seg")) {
        // `vlse32` (strided) vs `vlseg2e32` (unit-stride segment).
        if r.starts_with("eg") {
            (0, rest)
        } else {
            (2, r)
        }
    } else {
        (0, rest)
    };
    let (nf, rest) = match rest.strip_prefix("seg") {
        Some(r) => {
            let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
            let nf: u32 = digits.parse().ok()?;
            if !(2..=8).contains(&nf) {
                return None;
            }
            (nf, &r[digits.len()..])
        }
        None => (1, rest),
    };
    let e = if kind & 1 == 1 { rest.strip_prefix("ei")? } else { rest.strip_prefix('e')? };
    let w = width(e)?;
    if ff && kind != 0 {
        return None;
    }
    Some((store, kind, if ff { 16 } else { 0 }, nf, w))
}

/// Encode a vector instruction; `None` if `mnem` is not a vector mnemonic.
pub fn encode(mnem: &str, ops: &[String], line: usize, ev: &dyn Fn(&str) -> SimResult<i64>) -> Option<SimResult<u32>> {
    let r = match mnem {
        "vsetvli" | "vsetivli" => Some((|| {
            if ops.len() < 3 {
                return Err(err(line, format!("`{mnem}` expects rd, avl, vtype")));
            }
            let rd = xreg(&ops[0], line)? as u32;
            let vt = parse_vtype(&ops[2..], line, ev)?;
            if mnem == "vsetvli" {
                let rs1 = xreg(&ops[1], line)? as u32;
                Ok(((vt & 0x7ff) << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x57)
            } else {
                let avl = ev(&ops[1])?;
                if !(0..32).contains(&avl) {
                    return Err(err(line, format!("vsetivli AVL {avl} out of range [0, 31]")));
                }
                Ok((3 << 30) | ((vt & 0x3ff) << 20) | ((avl as u32) << 15) | (7 << 12) | (rd << 7) | 0x57)
            }
        })()),
        "vsetvl" => Some((|| {
            if ops.len() != 3 {
                return Err(err(line, "`vsetvl` expects rd, rs1, rs2"));
            }
            let (rd, rs1, rs2) = (xreg(&ops[0], line)?, xreg(&ops[1], line)?, xreg(&ops[2], line)?);
            Ok((0x40 << 25) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | (7 << 12) | ((rd as u32) << 7) | 0x57)
        })()),
        _ => None,
    };
    if r.is_some() {
        return r;
    }
    if let Some(p) = pseudo(mnem, ops) {
        let (m, o) = p;
        return encode(m, &o, line, ev);
    }
    if let Some((store, mop, lumop, nf, width)) = parse_mem_mnemonic(mnem) {
        return Some(encode_mem(store, mop, lumop, nf, width, ops, line));
    }
    let def = VOPS.iter().find(|d| d.name == mnem)?;
    Some(encode_opv(def, ops, line, ev))
}

/// Instructions the multi-instruction pseudo `vmsge{u}.vx` expands to (0 if
/// `mnem` is not one), from its operands: unmasked and masked forms take
/// two, the masked form with a temporary `vt` and `vd` not v0 takes four.
pub fn multi_len(mnem: &str, ops: &[String]) -> usize {
    match mnem {
        "vmsge.vx" | "vmsgeu.vx" => {
            if ops.len() == 5 && parse_vreg(&ops[0]) != Some(0) {
                4
            } else {
                2
            }
        }
        _ => 0,
    }
}

/// Expand `vmsge{u}.vx` (no single instruction computes `>=` against a
/// scalar), following the RVV specification:
/// - `vmsge{u}.vx vd, va, x`: `vmslt{u}.vx vd, va, x` ; `vmnand.mm vd, vd, vd`
/// - `vmsge{u}.vx vd, va, x, v0.t` (vd not v0): `vmslt{u}.vx vd, va, x, v0.t` ;
///   `vmxor.mm vd, vd, v0`
/// - `vmsge{u}.vx vd, va, x, v0.t, vt` with vd = v0: `vmslt{u}.vx vt, va, x` ;
///   `vmandn.mm vd, vd, vt`; with another vd: `vmslt{u}.vx vt, va, x` ;
///   `vmandn.mm vt, v0, vt` ; `vmandn.mm vd, vd, v0` ; `vmor.mm vd, vt, vd`
pub fn encode_multi(
    mnem: &str,
    ops: &[String],
    line: usize,
    ev: &dyn Fn(&str) -> SimResult<i64>,
) -> Option<SimResult<Vec<u32>>> {
    let lt = match mnem {
        "vmsge.vx" => "vmslt.vx",
        "vmsgeu.vx" => "vmsltu.vx",
        _ => return None,
    };
    let one = |m: &str, o: &[&str]| -> SimResult<u32> {
        let o: Vec<String> = o.iter().map(|s| s.to_string()).collect();
        encode(m, &o, line, ev).unwrap()
    };
    Some((|| {
        let s: Vec<&str> = ops.iter().map(|x| x.trim()).collect();
        match s.as_slice() {
            [vd, va, x] => Ok(vec![one(lt, &[vd, va, x])?, one("vmnand.mm", &[vd, vd, vd])?]),
            [vd, va, x, "v0.t"] => {
                if parse_vreg(vd) == Some(0) {
                    return Err(err(line, format!("`{mnem}` with v0.t and vd = v0 needs a temporary register")));
                }
                Ok(vec![one(lt, &[vd, va, x, "v0.t"])?, one("vmxor.mm", &[vd, vd, "v0"])?])
            }
            [vd, va, x, "v0.t", vt] => {
                if parse_vreg(vd) == Some(0) {
                    Ok(vec![one(lt, &[vt, va, x])?, one("vmandn.mm", &[vd, vd, vt])?])
                } else {
                    Ok(vec![
                        one(lt, &[vt, va, x])?,
                        one("vmandn.mm", &[vt, "v0", vt])?,
                        one("vmandn.mm", &[vd, vd, "v0"])?,
                        one("vmor.mm", &[vd, vt, vd])?,
                    ])
                }
            }
            _ => Err(err(line, format!("`{mnem}` expects vd, va, rs1 [, v0.t [, vt]]"))),
        }
    })())
}

/// Common pseudo-instructions, rewritten to their base instruction.
fn pseudo(m: &str, ops: &[String]) -> Option<(&'static str, Vec<String>)> {
    let o = |i: usize| ops.get(i).cloned().unwrap_or_default();
    let mask = ops.get(2).cloned();
    let with_mask = |mut v: Vec<String>| {
        if let Some(mm) = &mask {
            v.push(mm.clone());
        }
        v
    };
    // Compares with swapped operands: `vmsgt.vv vd, va, vb` is `vmslt.vv vd, vb, va`.
    let swapped = |base: &'static str| {
        let mut v = vec![o(0), o(2), o(1)];
        if let Some(mm) = ops.get(3) {
            v.push(mm.clone());
        }
        (base, v)
    };
    Some(match m {
        "vmsgt.vv" => swapped("vmslt.vv"),
        "vmsgtu.vv" => swapped("vmsltu.vv"),
        "vmsge.vv" => swapped("vmsle.vv"),
        "vmsgeu.vv" => swapped("vmsleu.vv"),
        "vmfgt.vv" => swapped("vmflt.vv"),
        "vmfge.vv" => swapped("vmfle.vv"),
        "vneg.v" => ("vrsub.vx", with_mask(vec![o(0), o(1), "zero".into()])),
        "vnot.v" => ("vxor.vi", with_mask(vec![o(0), o(1), "-1".into()])),
        "vwcvt.x.x.v" => ("vwadd.vx", with_mask(vec![o(0), o(1), "zero".into()])),
        "vwcvtu.x.x.v" => ("vwaddu.vx", with_mask(vec![o(0), o(1), "zero".into()])),
        "vncvt.x.x.w" => ("vnsrl.wx", with_mask(vec![o(0), o(1), "zero".into()])),
        "vfneg.v" => ("vfsgnjn.vv", with_mask(vec![o(0), o(1), o(1)])),
        "vfabs.v" => ("vfsgnjx.vv", with_mask(vec![o(0), o(1), o(1)])),
        "vmmv.m" => ("vmand.mm", vec![o(0), o(1), o(1)]),
        "vmnot.m" => ("vmnand.mm", vec![o(0), o(1), o(1)]),
        "vmclr.m" => ("vmxor.mm", vec![o(0), o(0), o(0)]),
        "vmset.m" => ("vmxnor.mm", vec![o(0), o(0), o(0)]),
        _ => return None,
    })
}

fn encode_mem(store: bool, mop: u32, lumop: u32, nf: u32, width: u32, ops: &[String], line: usize) -> SimResult<u32> {
    let masked = ops.last().is_some_and(|s| s.trim() == "v0.t");
    let n = ops.len() - masked as usize;
    let whole = mop == 0 && (lumop == 8 || lumop == 11);
    let want = if mop == 0 { 2 } else { 3 };
    if n != want || (whole && masked) {
        return Err(err(line, format!("expected {want} operands{}", if whole { "" } else { " and an optional v0.t" })));
    }
    let vd = vreg(&ops[0], line)? as u32;
    let rs1 = base_reg(&ops[1], line)? as u32;
    let f2 = match mop {
        0 => lumop,
        2 => xreg(&ops[2], line)? as u32,
        _ => vreg(&ops[2], line)? as u32,
    };
    let opcode = if store { 0x27 } else { 0x07 };
    Ok(((nf - 1) << 29)
        | (mop << 26)
        | ((!masked as u32) << 25)
        | (f2 << 20)
        | (rs1 << 15)
        | (width << 12)
        | (vd << 7)
        | opcode)
}

fn encode_opv(d: &VDef, ops: &[String], line: usize, ev: &dyn Fn(&str) -> SimResult<i64>) -> SimResult<u32> {
    let pat = d.pat.as_bytes();
    let has_m = pat.contains(&b'm');
    let masked = has_m && ops.last().is_some_and(|s| s.trim() == "v0.t");
    let fixed = pat.iter().filter(|&&c| c != b'm').count();
    if ops.len() != fixed + masked as usize {
        return Err(err(line, format!("`{}` expects operands {}", d.name, d.pat)));
    }
    let (mut vd, mut vs1, mut vs2) = (0u32, 0u32, 0u32);
    let mut k = 0;
    for &c in pat {
        if c == b'm' {
            continue;
        }
        let s = &ops[k];
        k += 1;
        match c {
            b'd' => vd = vreg(s, line)? as u32,
            b'1' => vs1 = vreg(s, line)? as u32,
            b'2' => vs2 = vreg(s, line)? as u32,
            b'x' => vs1 = xreg(s, line)? as u32,
            b'f' => vs1 = freg(s, line)? as u32,
            b'X' => vd = xreg(s, line)? as u32,
            b'F' => vd = freg(s, line)? as u32,
            b'i' => {
                let v = ev(s)?;
                if !(-16..16).contains(&v) {
                    return Err(err(line, format!("immediate {v} out of range [-16, 15]")));
                }
                vs1 = (v as u32) & 31;
            }
            b'u' => {
                let v = ev(s)?;
                if !(0..32).contains(&v) {
                    return Err(err(line, format!("immediate {v} out of range [0, 31]")));
                }
                vs1 = v as u32;
            }
            b'0' => {
                if s.trim() != "v0" {
                    return Err(err(line, format!("expected v0, got `{s}`")));
                }
            }
            _ => unreachable!(),
        }
    }
    if d.vs1 != NA {
        vs1 = d.vs1 as u32;
    }
    if d.vs2 != NA {
        vs2 = d.vs2 as u32;
    }
    let vm = match d.vm {
        Vm::One => 1,
        Vm::Zero => 0,
        Vm::Opt => !masked as u32,
    };
    Ok(((d.f6 as u32) << 26) | (vm << 25) | (vs2 << 20) | (vs1 << 15) | ((d.f3 as u32) << 12) | (vd << 7) | 0x57)
}

/// Disassemble a vector instruction (any of the vector `Op`s).
pub fn disasm(i: &Inst) -> String {
    let raw = i.raw;
    let x = |r: u32| ABI_NAMES[(r & 31) as usize];
    let f = |r: u32| FABI_NAMES[(r & 31) as usize];
    let (rd, rs1, rs2) = ((raw >> 7) & 31, (raw >> 15) & 31, (raw >> 20) & 31);
    match i.op {
        Op::VSETVLI => format!("vsetvli {}, {}, {}", x(rd), x(rs1), fmt_vtype((raw >> 20) as u64 & 0x7ff)),
        Op::VSETIVLI => format!("vsetivli {}, {rs1}, {}", x(rd), fmt_vtype((raw >> 20) as u64 & 0x3ff)),
        Op::VSETVL => format!("vsetvl {}, {}, {}", x(rd), x(rs1), x(rs2)),
        Op::VLOAD | Op::VSTORE => {
            let Some(name) = mem_name(raw, i.op == Op::VSTORE) else { return format!(".word 0x{raw:08x}") };
            let m = MemFields::of(raw);
            let mut s = format!("{name} v{}, ({})", m.vd, x(m.rs1 as u32));
            match m.mop {
                0 => {}
                2 => s += &format!(", {}", x(m.rs2 as u32)),
                _ => s += &format!(", v{}", m.rs2),
            }
            if !m.vm {
                s += ", v0.t";
            }
            s
        }
        _ => {
            let Some(d) = super::vector::lookup_def(raw) else { return format!(".word 0x{raw:08x}") };
            let mask = if (raw >> 25) & 1 == 0 { ", v0.t" } else { "" };
            // The standard aliases, as GNU objdump prints them.
            let alias = match d.name {
                "vrsub.vx" if rs1 == 0 => Some("vneg.v"),
                "vxor.vi" if rs1 == 31 => Some("vnot.v"),
                "vfsgnjn.vv" if rs1 == rs2 => Some("vfneg.v"),
                "vfsgnjx.vv" if rs1 == rs2 => Some("vfabs.v"),
                "vwadd.vx" if rs1 == 0 => Some("vwcvt.x.x.v"),
                "vwaddu.vx" if rs1 == 0 => Some("vwcvtu.x.x.v"),
                "vnsrl.wx" if rs1 == 0 => Some("vncvt.x.x.w"),
                "vmxor.mm" if rs1 == rd && rs2 == rd => return format!("vmclr.m v{rd}"),
                "vmxnor.mm" if rs1 == rd && rs2 == rd => return format!("vmset.m v{rd}"),
                "vmand.mm" if rs1 == rs2 => Some("vmmv.m"),
                "vmnand.mm" if rs1 == rs2 => Some("vmnot.m"),
                _ => None,
            };
            if let Some(a) = alias {
                return format!("{a} v{rd}, v{rs2}{mask}");
            }
            let simm = (((rs1 as i32) << 27) >> 27).to_string();
            let mut parts: Vec<String> = vec![];
            for c in d.pat.bytes() {
                parts.push(match c {
                    b'd' => format!("v{rd}"),
                    b'1' => format!("v{rs1}"),
                    b'2' => format!("v{rs2}"),
                    b'x' => x(rs1).into(),
                    b'f' => f(rs1).into(),
                    b'i' => simm.clone(),
                    b'u' => rs1.to_string(),
                    b'X' => x(rd).into(),
                    b'F' => f(rd).into(),
                    b'0' => "v0".into(),
                    _ => {
                        if (raw >> 25) & 1 == 0 {
                            "v0.t".into()
                        } else {
                            continue;
                        }
                    }
                });
            }
            format!("{} {}", d.name, parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::asm::assemble;
    use super::super::decode::decode;
    use super::*;

    fn word(src: &str) -> u32 {
        let p = assemble(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        let t = p.text();
        u32::from_le_bytes([t[0], t[1], t[2], t[3]])
    }

    fn rt(src: &str) -> String {
        disasm(&decode(word(src)))
    }

    #[test]
    fn known_encodings() {
        // Encodings cross-checked with the GNU assembler.
        assert_eq!(word("vsetvli t0, a0, e32, m4, ta, ma"), 0x0d25_72d7);
        assert_eq!(word("vsetivli zero, 4, e8, mf2, tu, mu"), 0xc072_7057);
        assert_eq!(word("vsetvl a0, a1, a2"), 0x80c5_f557);
        assert_eq!(word("vle32.v v8, (a0)"), 0x0205_6407);
        assert_eq!(word("vse64.v v16, (a1), v0.t"), 0x0005_f827);
        assert_eq!(word("vlse16.v v4, (a0), a2"), 0x0ac5_5207);
        assert_eq!(word("vluxei32.v v4, (a0), v8"), 0x0685_6207);
        assert_eq!(word("vadd.vv v1, v2, v3"), 0x0221_80d7);
        assert_eq!(word("vadd.vx v1, v2, a0, v0.t"), 0x0025_40d7);
        assert_eq!(word("vadd.vi v1, v2, -16"), 0x0228_30d7);
        assert_eq!(word("vfmacc.vf v8, fa0, v16"), 0xb305_5457);
        assert_eq!(word("vmv.x.s a0, v4"), 0x4240_2557);
        assert_eq!(word("vmerge.vvm v8, v16, v24, v0"), 0x5d0c_0457);
        assert_eq!(word("vmv4r.v v8, v12"), 0x9ec1_b457);
        assert_eq!(word("vl8re32.v v0, (a0)"), 0xe285_6007);
        assert_eq!(word("vredsum.vs v1, v2, v3"), 0x0221_a0d7);
    }

    #[test]
    fn standard_aliases_disassemble_as_gnu_objdump_prints_them() {
        // (source, GNU objdump output) for the encodings binutils 2.42 gives.
        for (src, want) in [
            ("vneg.v v1, v2", "vneg.v v1, v2"),
            ("vrsub.vx v1, v2, zero, v0.t", "vneg.v v1, v2, v0.t"),
            ("vnot.v v1, v2", "vnot.v v1, v2"),
            ("vfneg.v v1, v2", "vfneg.v v1, v2"),
            ("vfsgnjn.vv v15, v4, v4, v0.t", "vfneg.v v15, v4, v0.t"),
            ("vfabs.v v1, v2", "vfabs.v v1, v2"),
            ("vmmv.m v1, v2", "vmmv.m v1, v2"),
            ("vmnot.m v1, v2", "vmnot.m v1, v2"),
            ("vmclr.m v3", "vmclr.m v3"),
            ("vmset.m v3", "vmset.m v3"),
            ("vwcvt.x.x.v v2, v4", "vwcvt.x.x.v v2, v4"),
            ("vwcvtu.x.x.v v2, v4", "vwcvtu.x.x.v v2, v4"),
            ("vncvt.x.x.w v1, v2", "vncvt.x.x.w v1, v2"),
            // Not aliases: different registers or a nonzero scalar.
            ("vrsub.vx v1, v2, a0", "vrsub.vx v1, v2, a0"),
            ("vmxor.mm v1, v2, v2", "vmxor.mm v1, v2, v2"),
            ("vfsgnjn.vv v1, v2, v3", "vfsgnjn.vv v1, v2, v3"),
        ] {
            assert_eq!(rt(src), want, "{src}");
        }
        assert_eq!(word("vneg.v v1, v2"), 0x0e20_40d7);
        assert_eq!(word("vmclr.m v3"), 0x6e31_a1d7);
    }

    #[test]
    fn every_table_entry_round_trips() {
        for d in VOPS {
            // Operands for the pattern.
            let mut ops: Vec<String> = vec![];
            for c in d.pat.bytes() {
                ops.push(
                    match c {
                        b'd' => "v8",
                        b'1' => "v16",
                        b'2' => "v24",
                        b'x' => "a1",
                        b'f' => "fa1",
                        b'i' => "-3",
                        b'u' => "7",
                        b'X' => "a0",
                        b'F' => "fa0",
                        b'0' => "v0",
                        _ => "v0.t",
                    }
                    .into(),
                );
            }
            let src = format!("{} {}", d.name, ops.join(", "));
            let w = word(&src);
            let i = decode(w);
            assert_eq!(i.op, Op::VARITH, "{src}");
            assert_eq!(disasm(&i), src, "{w:08x}");
        }
    }

    /// Every OP-V table entry (and the other new instructions) assembled by
    /// the GNU assembler (binutils 2.42, `-march=rv64gcv_zvfh`, plus the
    /// scalar extensions): our encoding must be the same word, and the
    /// disassembly of an OP-V word must be its source line.
    #[test]
    fn encodings_match_the_gnu_assembler() {
        let files = [
            (include_str!("../../../tests/data/rvv_gnu_encodings.txt"), true),
            (include_str!("../../../tests/data/rv_gnu_encodings_misc.txt"), false),
        ];
        let mut n = 0;
        for (text, opv) in files {
            for l in text.lines().filter(|l| !l.trim().is_empty()) {
                let (w, src) = l.split_once('\t').unwrap();
                let want = u32::from_str_radix(w.trim(), 16).unwrap();
                assert_eq!(word(src), want, "{src}");
                if opv {
                    assert_eq!(disasm(&decode(want)), src.trim(), "{want:08x}");
                }
                n += 1;
            }
        }
        assert_eq!(n, 314 + 74);
    }

    #[test]
    fn memory_forms_round_trip() {
        for src in [
            "vle8.v v1, (a0)",
            "vle16ff.v v2, (a1), v0.t",
            "vlseg3e32.v v4, (a2)",
            "vlseg2e8ff.v v6, (sp)",
            "vlsseg4e64.v v8, (a0), t1",
            "vloxseg2ei16.v v10, (a0), v20",
            "vsuxei64.v v12, (a3), v4, v0.t",
            "vsoxei8.v v1, (a0), v2",
            "vssseg2e16.v v2, (a0), a5",
            "vsseg8e8.v v0, (a0)",
            "vl1re8.v v3, (a0)",
            "vl2re16.v v2, (a0)",
            "vs4r.v v4, (a0)",
            "vlm.v v0, (a0)",
            "vsm.v v1, (t0)",
        ] {
            assert_eq!(rt(src), src);
        }
        // Aliases.
        assert_eq!(rt("vl1r.v v3, (a0)"), "vl1re8.v v3, (a0)");
        assert_eq!(rt("vle32.v v8, 0(a0)"), "vle32.v v8, (a0)");
        assert!(assemble("vs3r.v v3, (a0)").is_err());
        assert!(assemble("vsse32.v v1, (a0)").is_err());
        assert!(assemble("vl1re32.v v1, (a0), v0.t").is_err());
    }

    fn words(src: &str) -> Vec<u32> {
        let p = assemble(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        p.text().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn compare_pseudos_expand_as_specified() {
        // Swapped operands.
        for (p, base) in [
            ("vmsgt.vv v1, v2, v3", "vmslt.vv v1, v3, v2"),
            ("vmsgtu.vv v1, v2, v3, v0.t", "vmsltu.vv v1, v3, v2, v0.t"),
            ("vmsge.vv v1, v2, v3", "vmsle.vv v1, v3, v2"),
            ("vmsgeu.vv v1, v2, v3", "vmsleu.vv v1, v3, v2"),
            ("vmfgt.vv v1, v2, v3", "vmflt.vv v1, v3, v2"),
            ("vmfge.vv v1, v2, v3, v0.t", "vmfle.vv v1, v3, v2, v0.t"),
        ] {
            assert_eq!(words(p), words(base), "{p}");
        }
        // vmsge{u}.vx, the three forms of the specification.
        assert_eq!(words("vmsge.vx v1, v2, a0"), words("vmslt.vx v1, v2, a0\nvmnand.mm v1, v1, v1"));
        assert_eq!(words("vmsgeu.vx v1, v2, a0, v0.t"), words("vmsltu.vx v1, v2, a0, v0.t\nvmxor.mm v1, v1, v0"));
        assert_eq!(words("vmsge.vx v0, v2, a0, v0.t, v3"), words("vmslt.vx v3, v2, a0\nvmandn.mm v0, v0, v3"));
        assert_eq!(
            words("vmsge.vx v1, v2, a0, v0.t, v3"),
            words("vmslt.vx v3, v2, a0\nvmandn.mm v3, v0, v3\nvmandn.mm v1, v1, v0\nvmor.mm v1, v3, v1")
        );
        // Labels after a multi-instruction pseudo land correctly.
        let w = words("vmsge.vx v1, v2, a0\nj 1f\n1: nop");
        assert_eq!((w.len(), super::super::decode::decode32(w[2]).imm), (4, 4));
        assert!(assemble("vmsge.vx v0, v2, a0, v0.t").is_err());
    }

    #[test]
    fn vset_and_pseudos() {
        assert_eq!(rt("vsetvli a0, a1, e64, mf8, ta, mu"), "vsetvli a0, a1, e64, mf8, ta, mu");
        assert_eq!(rt("vsetivli t0, 31, e16, m2, tu, ma"), "vsetivli t0, 31, e16, m2, tu, ma");
        assert_eq!(rt("vsetvli a0, a1, 0x7ff"), "vsetvli a0, a1, 0x7ff");
        assert_eq!(rt("vneg.v v1, v2"), "vneg.v v1, v2");
        assert_eq!(rt("vnot.v v1, v2, v0.t"), "vnot.v v1, v2, v0.t");
        assert_eq!(rt("vmclr.m v3"), "vmclr.m v3");
        assert_eq!(rt("vfabs.v v1, v2"), "vfabs.v v1, v2");
        assert!(assemble("vsetvli a0, a1, m2").is_err());
        assert!(assemble("vsetivli a0, 32, e8").is_err());
        assert!(assemble("vadd.vi v1, v2, 16").is_err());
        assert!(assemble("vsll.vi v1, v2, -1").is_err());
        assert!(assemble("vmerge.vvm v1, v2, v3, v1").is_err());
    }
}
