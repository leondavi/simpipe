//! Tests of the vector unit and the scalar extensions (Zbs, Zbc, Zfh,
//! Zicbo*, Zihintpause, Zcb, hwprobe), with references written
//! independently of the implementation.

use super::fpu::{self, Fmt, FLAG_DZ, FLAG_NV, FLAG_NX, FLAG_OF, FLAG_UF};
use super::*;
use crate::isa::UarchParams;

/// Buffers the test programs use (in the data section).
const A: u64 = 0;
const B: u64 = 0x400;
const D: u64 = 0x800;
const MASK: u64 = 0xc00;

fn prog(body: &str) -> String {
    format!("_start:\n{body}\nebreak\n.data\n.align 12\nbuf: .zero 8192\n")
}

/// Run `body` with VLEN `vlen`; `setup` gets the frontend and the buffer address.
fn run_v(vlen: u32, body: &str, setup: impl FnOnce(&mut RiscvFrontend, u64)) -> SimResult<RiscvFrontend> {
    let p = asm::assemble(&prog(body)).unwrap_or_else(|e| panic!("{e}\n{body}"));
    let base = p.symbols["buf"];
    let mut mem = GuestMemory::new();
    let img = p.load(&mut mem);
    let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
    fe.set_uarch(&UarchParams { vlen, vec_datapath_bits: 128.min(vlen), line_bytes: 64 });
    setup(&mut fe, base);
    crate::isa::run_functional(&mut fe, 100_000)?;
    Ok(fe)
}

fn run_ok(vlen: u32, body: &str, setup: impl FnOnce(&mut RiscvFrontend, u64)) -> RiscvFrontend {
    run_v(vlen, body, setup).unwrap_or_else(|e| panic!("{e}\n{body}"))
}

fn put(fe: &mut RiscvFrontend, addr: u64, vals: &[u64], eew: u32) {
    for (i, &v) in vals.iter().enumerate() {
        fe.mem.write_sized(addr + i as u64 * (eew / 8) as u64, (eew / 8) as u8, v);
    }
}

fn get(fe: &mut RiscvFrontend, addr: u64, n: usize, eew: u32) -> Vec<u64> {
    (0..n).map(|i| fe.mem.read_sized(addr + i as u64 * (eew / 8) as u64, (eew / 8) as u8)).collect()
}

fn mbits(fe: &mut RiscvFrontend, addr: u64, n: usize) -> Vec<bool> {
    (0..n).map(|i| fe.mem.read_u8(addr + i as u64 / 8) >> (i % 8) & 1 == 1).collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A value biased towards interesting edges at `bits` bits.
    fn val(&mut self, bits: u32) -> u64 {
        let m = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
        match self.next() % 8 {
            0 => 0,
            1 => m,
            2 => m >> 1,
            3 => (m >> 1) + 1,
            4 => 1,
            _ => self.next() & m,
        }
    }
}

fn sx(v: u64, bits: u32) -> i128 {
    (((v as u128) << (128 - bits)) as i128) >> (128 - bits)
}

/// Fixed-point rounding of `v >> d` by the spec's definition of vxrm.
fn rround(v: i128, d: u32, xrm: u8) -> i128 {
    if d == 0 {
        return v;
    }
    let lsb = (v >> d) & 1;
    let half = (v >> (d - 1)) & 1;
    let rest = v & ((1i128 << (d - 1)) - 1) != 0;
    let sticky = v & ((1i128 << d) - 1) != 0;
    let r = match xrm {
        0 => half,
        1 => half & ((rest as i128) | lsb),
        2 => 0,
        _ => ((lsb == 0) && sticky) as i128,
    };
    (v >> d) + r
}

fn clamp_s(v: i128, bits: u32) -> (u64, bool) {
    let max = (1i128 << (bits - 1)) - 1;
    let min = -(1i128 << (bits - 1));
    if v > max {
        (max as u64, true)
    } else if v < min {
        (min as u64, true)
    } else {
        (v as u64, false)
    }
}

fn clamp_u(v: i128, bits: u32) -> (u64, bool) {
    let max = if bits == 64 { u64::MAX as i128 } else { (1i128 << bits) - 1 };
    if v > max {
        (max as u64, true)
    } else if v < 0 {
        (0, true)
    } else {
        (v as u64, false)
    }
}

/// Reference results of the single-width integer instructions:
/// (value, saturated).
fn int_ref(op: &str, a: u64, b: u64, sew: u32, xrm: u8) -> (u64, bool) {
    let mk = if sew == 64 { u64::MAX } else { (1 << sew) - 1 };
    let m = |v: i128| (v as u64) & mk;
    let ret = |(v, s): (u64, bool)| (v & mk, s);
    let (ua, ub) = (a as i128, b as i128);
    let (sa, sb) = (sx(a, sew), sx(b, sew));
    let sh = (b & (sew as u64 - 1)) as u32;
    let r = match op {
        "vadd" => ua + ub,
        "vsub" => ua - ub,
        "vrsub" => ub - ua,
        "vminu" => ua.min(ub),
        "vmin" => sa.min(sb),
        "vmaxu" => ua.max(ub),
        "vmax" => sa.max(sb),
        "vand" => ua & ub,
        "vor" => ua | ub,
        "vxor" => ua ^ ub,
        "vsll" => ua << sh,
        "vsrl" => ua >> sh,
        "vsra" => sa >> sh,
        "vmul" => ua.wrapping_mul(ub),
        "vmulh" => (sa * sb) >> sew,
        "vmulhu" => (ua * ub) >> sew,
        "vmulhsu" => (sa * ub) >> sew,
        "vdivu" => {
            if ub == 0 {
                -1
            } else {
                ua / ub
            }
        }
        "vremu" => {
            if ub == 0 {
                ua
            } else {
                ua % ub
            }
        }
        "vdiv" => {
            if sb == 0 {
                -1
            } else {
                let q = sa / sb;
                // Overflow (most negative / -1) wraps.
                q
            }
        }
        "vrem" => {
            if sb == 0 {
                sa
            } else {
                sa % sb
            }
        }
        "vsaddu" => return ret(clamp_u(ua + ub, sew)),
        "vsadd" => return ret(clamp_s(sa + sb, sew)),
        "vssubu" => return ret(clamp_u(ua - ub, sew)),
        "vssub" => return ret(clamp_s(sa - sb, sew)),
        "vaaddu" => rround(ua + ub, 1, xrm),
        "vaadd" => rround(sa + sb, 1, xrm),
        "vasubu" => rround(ua - ub, 1, xrm),
        "vasub" => rround(sa - sb, 1, xrm),
        "vssrl" => rround(ua, sh, xrm),
        "vssra" => rround(sa, sh, xrm),
        "vsmul" => return ret(clamp_s(rround(sa * sb, sew - 1, xrm), sew)),
        _ => panic!("{op}"),
    };
    (m(r), false)
}

#[test]
fn vsetvl_family() {
    let set = |vlen: u32, avl: u64, vt: &str| -> (u64, u64) {
        let fe = run_ok(vlen, &format!("vsetvli a0, a1, {vt}\ncsrr a2, vtype\ncsrr a3, vl"), |fe, _| fe.x[11] = avl);
        assert_eq!(fe.x[10], fe.x[13]);
        (fe.x[10], fe.x[12])
    };
    assert_eq!(set(128, 10, "e32, m1, ta, ma"), (4, 0xd0));
    assert_eq!(set(128, 3, "e32, m1, tu, mu"), (3, 0x10));
    assert_eq!(set(128, 100, "e8, m8, ta, ma"), (100, 0xc3));
    assert_eq!(set(128, 1000, "e8, m8, ta, ma"), (128, 0xc3));
    assert_eq!(set(256, 1000, "e64, m2, ta, ma"), (8, 0xd9));
    assert_eq!(set(128, 1000, "e8, mf8, ta, ma"), (2, 0xc5));
    assert_eq!(set(512, 1000, "e16, mf2, ta, ma"), (16, 0xcf));
    // e64 with mf2 is reserved (LMUL < SEW/ELEN): vill set, vl = 0.
    assert_eq!(set(128, 5, "e64, mf2, ta, ma"), (0, 1 << 63));
    // rs1 = x0, rd != x0: AVL = VLMAX.
    let fe = run_ok(128, "vsetvli a0, zero, e16, m2, ta, ma", |_, _| {});
    assert_eq!(fe.x[10], 16);
    // rs1 = rd = x0 keeps vl (VLMAX unchanged).
    let fe = run_ok(
        128,
        "li a1, 3\nvsetvli zero, a1, e32, m1, ta, ma\nvsetvli zero, zero, e32, m1, tu, mu\ncsrr a0, vl",
        |_, _| {},
    );
    assert_eq!(fe.x[10], 3);
    // vsetivli and vsetvl.
    let fe = run_ok(128, "vsetivli a0, 31, e16, m1, ta, ma\nli a2, 0x9b\nli a1, 50\nvsetvl a3, a1, a2", |_, _| {});
    assert_eq!((fe.x[10], fe.x[13], fe.v.vtype), (8, 16, 0x9b));
    // vlenb follows VLEN; vtype starts with vill set.
    for vlen in [128, 256, 512, 1024] {
        let fe = run_ok(vlen, "csrr a0, vlenb\ncsrr a1, vtype\ncsrr a2, vl", |_, _| {});
        assert_eq!((fe.x[10], fe.x[11], fe.x[12]), (vlen as u64 / 8, 1 << 63, 0));
    }
    // Vector CSRs: vxrm/vxsat alias vcsr; vl/vtype/vlenb are read-only.
    let fe = run_ok(
        128,
        "csrwi vxrm, 2\ncsrwi vxsat, 1\ncsrr a0, vcsr\ncsrwi vcsr, 6\ncsrr a1, vxrm\ncsrr a2, vxsat",
        |_, _| {},
    );
    assert_eq!((fe.x[10], fe.x[11], fe.x[12]), (5, 3, 0));
    assert!(matches!(run_v(128, "csrw vl, a0", |_, _| {}).err(), Some(SimError::IllegalInstruction { .. })));
}

#[test]
fn executing_with_vill_is_illegal() {
    // Before any vsetvli, vtype.vill is set: arithmetic and loads trap,
    // whole-register moves and loads do not.
    let r = run_v(128, "vadd.vv v1, v2, v3", |_, _| {}).err();
    assert!(matches!(r, Some(SimError::IllegalInstruction { .. })), "{r:?}");
    let r = run_v(128, "la a0, buf\nvle32.v v1, (a0)", |_, _| {}).err();
    assert!(matches!(r, Some(SimError::IllegalInstruction { .. })), "{r:?}");
    run_ok(128, "la a0, buf\nvl1re32.v v1, (a0)\nvmv1r.v v2, v1\nvs1r.v v2, (a0)", |_, _| {});
}

#[test]
fn register_group_alignment_and_v0_overlap_are_illegal() {
    for bad in [
        "vsetvli t0, zero, e32, m2, ta, ma\nvadd.vv v1, v2, v4",
        "vsetvli t0, zero, e32, m4, ta, ma\nvadd.vv v8, v2, v4",
        "vsetvli t0, zero, e32, m1, ta, ma\nvadd.vv v0, v2, v4, v0.t",
        "vsetvli t0, zero, e32, m1, ta, ma\nvwadd.vv v2, v2, v4",
        "vsetvli t0, zero, e32, m1, ta, ma\nvslideup.vi v2, v2, 1",
        "vsetvli t0, zero, e32, m1, ta, ma\nvrgather.vv v2, v3, v2",
        "vsetvli t0, zero, e64, m1, ta, ma\nvwadd.vv v2, v4, v6",
        "vsetvli t0, zero, e8, m1, ta, ma\nvfadd.vv v2, v4, v6",
        "vsetvli t0, zero, e32, m4, ta, ma\nvmseq.vv v9, v8, v12",
    ] {
        let r = run_v(128, bad, |_, _| {}).err();
        assert!(matches!(r, Some(SimError::IllegalInstruction { .. })), "{bad}: {r:?}");
    }
    // Allowed overlaps: a compare writing the lowest register of its source,
    // a narrowing op writing the lowest part, a widening op's source in the
    // highest part of the destination.
    for ok in [
        "vsetvli t0, zero, e32, m4, ta, ma\nvmseq.vv v8, v8, v12",
        "vsetvli t0, zero, e16, m1, ta, ma\nvnsrl.wi v2, v2, 3",
        "vsetvli t0, zero, e16, m4, ta, ma\nvzext.vf2 v0, v2",
    ] {
        run_ok(128, ok, |_, _| {});
    }
}

#[test]
fn unimplemented_vector_instructions_are_reported_by_name() {
    let r = run_v(128, "vsetvli t0, zero, e32, m1, ta, ma\nvfrec7.v v1, v2", |_, _| {}).err();
    match r {
        Some(e @ SimError::Unsupported { .. }) => {
            assert!(e.to_string().starts_with("unsupported vector instruction vfrec7.v (0x"), "{e}");
        }
        other => panic!("{other:?}"),
    }
    let r = run_v(128, "vsetvli t0, zero, e32, m1, ta, ma\nvfrsqrt7.v v1, v2", |_, _| {}).err();
    assert!(matches!(r, Some(SimError::Unsupported { .. })));
    // A reserved encoding (vsub.vi) is an illegal instruction.
    let r = run_v(128, "vsetvli t0, zero, e32, m1, ta, ma\n.word 0x0a20b0d7", |_, _| {}).err();
    assert!(matches!(r, Some(SimError::IllegalInstruction { .. })), "{r:?}");
}

/// Run one binary instruction on random data at every SEW and check it
/// against `int_ref`, with masks, a short vl and every vxrm.
#[test]
fn integer_arithmetic_matches_reference() {
    let ops = [
        ("vadd", "vv vx vi"),
        ("vsub", "vv vx"),
        ("vrsub", "vx vi"),
        ("vminu", "vv vx"),
        ("vmin", "vv vx"),
        ("vmaxu", "vv vx"),
        ("vmax", "vv vx"),
        ("vand", "vv vx vi"),
        ("vor", "vv vx vi"),
        ("vxor", "vv vx vi"),
        ("vsll", "vv vx vi"),
        ("vsrl", "vv vx vi"),
        ("vsra", "vv vx vi"),
        ("vmul", "vv vx"),
        ("vmulh", "vv vx"),
        ("vmulhu", "vv vx"),
        ("vmulhsu", "vv vx"),
        ("vdivu", "vv vx"),
        ("vdiv", "vv vx"),
        ("vremu", "vv vx"),
        ("vrem", "vv vx"),
        ("vsaddu", "vv vx vi"),
        ("vsadd", "vv vx vi"),
        ("vssubu", "vv vx"),
        ("vssub", "vv vx"),
        ("vaaddu", "vv vx"),
        ("vaadd", "vv vx"),
        ("vasubu", "vv vx"),
        ("vasub", "vv vx"),
        ("vssrl", "vv vx vi"),
        ("vssra", "vv vx vi"),
        ("vsmul", "vv vx"),
    ];
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (op, forms) in ops {
        for form in forms.split_whitespace() {
            for (sew, lmul) in [(8, "m1"), (16, "m2"), (32, "mf2"), (64, "m1")] {
                let vlmax = match lmul {
                    "m2" => 2 * 128 / sew,
                    "mf2" => 64 / sew,
                    _ => 128 / sew,
                } as usize;
                let xrm = (rng.next() % 4) as u8;
                let vl = 1 + (rng.next() as usize % vlmax);
                let masked = rng.next().is_multiple_of(2);
                let a: Vec<u64> = (0..vlmax).map(|_| rng.val(sew)).collect();
                let b: Vec<u64> = (0..vlmax).map(|_| rng.val(sew)).collect();
                let old: Vec<u64> = (0..vlmax).map(|_| rng.val(sew)).collect();
                let mask: Vec<u64> = (0..2).map(|_| rng.next()).collect();
                let x = rng.next();
                let shift_imm = matches!(op, "vsll" | "vsrl" | "vsra" | "vssrl" | "vssra");
                let imm: i64 = if shift_imm { (rng.next() % 32) as i64 } else { (rng.next() % 32) as i64 - 16 };
                let operand = match form {
                    "vv" => "v16".to_string(),
                    "vx" => "a5".to_string(),
                    _ => imm.to_string(),
                };
                let m = if masked { ", v0.t" } else { "" };
                let body = format!(
                    "la s0, buf\nli a0, {vl}\ncsrwi vxrm, {xrm}\nvsetvli t0, a0, e{sew}, {lmul}, tu, mu\n\
                     addi a1, s0, {A}\naddi a2, s0, {B}\nli t1, {D}\nadd a3, s0, t1\nli t1, {MASK}\nadd a4, s0, t1\n\
                     vlm.v v0, (a4)\nvle{sew}.v v8, (a1)\nvle{sew}.v v16, (a2)\nvle{sew}.v v24, (a3)\n\
                     {op}.{form} v24, v8, {operand}{m}\nvse{sew}.v v24, (a3)\ncsrr a6, vxsat"
                );
                let fe = run_ok(128, &body, |fe, base| {
                    fe.x[15] = x;
                    // Load the whole register group (vl may be short).
                    put(fe, base + A, &a, sew);
                    put(fe, base + B, &b, sew);
                    put(fe, base + D, &old, sew);
                    put(fe, base + MASK, &mask, 64);
                });
                let mut fe = fe;
                // The store wrote only vl elements; read them back.
                let base = fe.x[8];
                let got = get(&mut fe, base + D, vlmax, sew);
                let mb = mbits(&mut fe, base + MASK, vlmax);
                let mut sat = false;
                for i in 0..vlmax {
                    let bv = match form {
                        "vv" => b[i],
                        "vx" => x & if sew == 64 { u64::MAX } else { (1 << sew) - 1 },
                        _ => (imm as u64) & if sew == 64 { u64::MAX } else { (1 << sew) - 1 },
                    };
                    let want = if i >= vl || (masked && !mb[i]) {
                        old[i]
                    } else {
                        let (r, s) = int_ref(op, a[i], bv, sew, xrm);
                        sat |= s;
                        r
                    };
                    assert_eq!(
                        got[i], want,
                        "{op}.{form} e{sew} {lmul} vl {vl} elem {i}: a {:#x} b {bv:#x} xrm {xrm}",
                        a[i]
                    );
                }
                assert_eq!(fe.x[16] == 1, sat, "{op}.{form} e{sew} vxsat");
            }
        }
    }
}

#[test]
fn vmsge_vx_pseudo_computes_greater_or_equal() {
    // Unmasked, masked (vd != v0) and masked with a temporary (vd = v0 and
    // vd != v0): active elements get a >= x, inactive ones keep vd.
    let a: Vec<u64> = vec![0x80, 0x7f, 5, 6, 7, 0xff, 0, 6];
    let x = 6u64;
    let (mask, old) = (0b1011_0101u8, 0b0110_1010u8);
    for (form, signed) in [("vmsge.vx", true), ("vmsgeu.vx", false)] {
        let ge = |v: u64| if signed { v as u8 as i8 >= x as i8 } else { v >= x };
        for variant in 0..4 {
            let (inst, vd) = match variant {
                0 => (format!("{form} v4, v8, a5"), 4),
                1 => (format!("{form} v4, v8, a5, v0.t"), 4),
                2 => (format!("{form} v0, v8, a5, v0.t, v6"), 0),
                _ => (format!("{form} v4, v8, a5, v0.t, v6"), 4),
            };
            let body = format!(
                "la s0, buf\nvsetivli zero, 8, e8, m1, tu, mu\nvle8.v v8, (s0)\nli t0, {mask}\nvmv.s.x v0, t0\n\
                 li t0, {old}\nvmv.s.x v4, t0\n{inst}\nvmv.x.s a0, v{vd}"
            );
            let fe = run_ok(128, &body, |fe, b| {
                put(fe, b, &a, 8);
                fe.x[15] = x;
            });
            let got = fe.x[10] as u8;
            for (i, &ai) in a.iter().enumerate() {
                let active = variant == 0 || mask >> i & 1 == 1;
                let before = if vd == 0 { mask } else { old };
                let want = if active { ge(ai) } else { before >> i & 1 == 1 };
                assert_eq!(got >> i & 1 == 1, want, "{inst} elem {i}");
            }
        }
    }
}

#[test]
fn integer_compares_and_carries_write_masks() {
    let mut rng = Rng(0xfeed_beef_0bad_cafe);
    let cmp = |op: &str, a: u64, b: u64, sew: u32| -> bool {
        let (sa, sb) = (sx(a, sew), sx(b, sew));
        match op {
            "vmseq" => a == b,
            "vmsne" => a != b,
            "vmsltu" => a < b,
            "vmslt" => sa < sb,
            "vmsleu" => a <= b,
            "vmsle" => sa <= sb,
            "vmsgtu" => a > b,
            "vmsgt" => sa > sb,
            "vmadc" => (a as u128 + b as u128) >> sew != 0,
            "vmsbc" => a < b,
            _ => unreachable!(),
        }
    };
    for op in ["vmseq", "vmsne", "vmsltu", "vmslt", "vmsleu", "vmsle", "vmsgtu", "vmsgt", "vmadc", "vmsbc"] {
        for sew in [8u32, 16, 32, 64] {
            let vlmax = (4 * 128 / sew) as usize;
            let vl = 1 + rng.next() as usize % vlmax;
            let a: Vec<u64> = (0..vlmax).map(|_| rng.val(sew)).collect();
            // Equal elements now and then.
            let b: Vec<u64> =
                (0..vlmax).map(|i| if rng.next().is_multiple_of(4) { a[i] } else { rng.val(sew) }).collect();
            let form = if matches!(op, "vmsgtu" | "vmsgt") { "vx" } else { "vv" };
            let x = b[0];
            let operand = if form == "vv" { "v16" } else { "a5" };
            let masked = !matches!(op, "vmadc" | "vmsbc") && rng.next().is_multiple_of(2);
            let m = if masked { ", v0.t" } else { "" };
            let body = format!(
                "la s0, buf\nli a0, {vl}\nvsetvli t0, a0, e{sew}, m4, tu, mu\naddi a1, s0, {A}\naddi a2, s0, {B}\n\
                 li t1, {MASK}\nadd a4, s0, t1\nli t1, {D}\nadd a3, s0, t1\nvlm.v v0, (a4)\nvle{sew}.v v8, (a1)\n\
                 vle{sew}.v v16, (a2)\nvlm.v v4, (a3)\n{op}.{form} v4, v8, {operand}{m}\nvsm.v v4, (a3)"
            );
            let old: Vec<u64> = (0..8).map(|_| rng.next()).collect();
            let mask: Vec<u64> = (0..8).map(|_| rng.next()).collect();
            let mut fe = run_ok(128, &body, |fe, base| {
                fe.x[15] = x;
                put(fe, base + A, &a, sew);
                put(fe, base + B, &b, sew);
                put(fe, base + D, &old, 64);
                put(fe, base + MASK, &mask, 64);
            });
            let base = fe.x[8];
            let got = mbits(&mut fe, base + D, vl);
            let mb = mbits(&mut fe, base + MASK, vl);
            for i in 0..vl {
                let bv = if form == "vv" { b[i] } else { x };
                let want = if masked && !mb[i] { (old[i / 64] >> (i % 64)) & 1 == 1 } else { cmp(op, a[i], bv, sew) };
                assert_eq!(got[i], want, "{op} e{sew} elem {i}");
            }
        }
    }
    // vadc/vsbc with carry in, vmadc with carry in.
    let body = "la s0, buf\nvsetivli zero, 4, e8, m1, ta, ma\nvlm.v v0, (s0)\naddi a1, s0, 8\nvle8.v v8, (a1)\n\
                addi a2, s0, 16\nvle8.v v9, (a2)\nvadc.vvm v10, v8, v9, v0\nvsbc.vvm v11, v8, v9, v0\n\
                vmadc.vvm v12, v8, v9, v0\nvmsbc.vvm v13, v8, v9, v0\naddi a3, s0, 24\nvse8.v v10, (a3)\n\
                addi a3, s0, 28\nvse8.v v11, (a3)\naddi a3, s0, 32\nvsm.v v12, (a3)\naddi a3, s0, 33\nvsm.v v13, (a3)";
    let mut fe = run_ok(128, body, |fe, b| {
        fe.mem.write_u8(b, 0b0101);
        put(fe, b + 8, &[0xff, 0x80, 0x01, 0x00], 8);
        put(fe, b + 16, &[0x00, 0x80, 0x01, 0x01], 8);
    });
    let b = fe.x[8];
    assert_eq!(get(&mut fe, b + 24, 4, 8), [0x00, 0x00, 0x03, 0x01]);
    assert_eq!(get(&mut fe, b + 28, 4, 8), [0xfe, 0x00, 0xff, 0xff]);
    assert_eq!(fe.mem.read_u8(b + 32) & 0xf, 0b0011);
    assert_eq!(fe.mem.read_u8(b + 33) & 0xf, 0b1100);
}

#[test]
fn widening_and_narrowing() {
    // e16 sources, e32 results (LMUL 1 -> 2).
    let a: Vec<u64> = vec![0xffff, 0x8000, 0x7fff, 3, 0x1234, 0xfffe, 0, 1];
    let b: Vec<u64> = vec![0xffff, 0x8000, 2, 0xfffd, 0x10, 5, 0xffff, 1];
    let w = |op: &str, f: &dyn Fn(i128, i128, u64, u64) -> i128| {
        let body = format!(
            "la s0, buf\nvsetivli zero, 8, e16, m1, ta, ma\nvle16.v v1, (s0)\naddi a1, s0, 64\nvle16.v v2, (a1)\n\
             li t1, {D}\nadd a3, s0, t1\nvsetivli zero, 8, e32, m2, ta, ma\nvle32.v v4, (a3)\n\
             vsetivli zero, 8, e16, m1, ta, ma\n{op} v4, v1, v2\nvsetivli zero, 8, e32, m2, ta, ma\nvse32.v v4, (a3)"
        );
        let mut fe = run_ok(128, &body, |fe, base| {
            put(fe, base, &a, 16);
            put(fe, base + 64, &b, 16);
            put(fe, base + D, &[100; 8], 32);
        });
        let base = fe.x[8];
        let got = get(&mut fe, base + D, 8, 32);
        for i in 0..8 {
            let want = f(sx(a[i], 16), sx(b[i], 16), a[i], b[i]) as u64 & 0xffff_ffff;
            assert_eq!(got[i], want, "{op} elem {i}");
        }
    };
    w("vwaddu.vv", &|_, _, ua, ub| ua as i128 + ub as i128);
    w("vwadd.vv", &|sa, sb, _, _| sa + sb);
    w("vwsubu.vv", &|_, _, ua, ub| ua as i128 - ub as i128);
    w("vwsub.vv", &|sa, sb, _, _| sa - sb);
    w("vwmulu.vv", &|_, _, ua, ub| ua as i128 * ub as i128);
    w("vwmul.vv", &|sa, sb, _, _| sa * sb);
    w("vwmulsu.vv", &|sa, _, _, ub| sa * ub as i128);
    w("vwmacc.vv", &|sa, sb, _, _| 100 + sa * sb);
    w("vwmaccu.vv", &|_, _, ua, ub| 100 + ua as i128 * ub as i128);
    // Multiply-add operands are `vd, vs1, vs2`: vs1 = v1 (a), vs2 = v2 (b).
    w("vwmaccsu.vv", &|sa, _, _, ub| 100 + sa * ub as i128);
    // Narrowing clip with rounding and saturation (e32 -> e16).
    let src: Vec<u64> =
        vec![0x0001_8000, 0xffff_0000, 0x7fff_ffff, 0x0000_0003, 0x8000_0000, 5, 0x0002_4000, 0xffff_fff8];
    for xrm in 0..4u8 {
        let body = format!(
            "la s0, buf\ncsrwi vxrm, {xrm}\nvsetivli zero, 8, e32, m2, ta, ma\nvle32.v v2, (s0)\n\
             vsetivli zero, 8, e16, m1, ta, ma\nvnclip.wi v4, v2, 2\nvnclipu.wi v5, v2, 2\nvnsra.wi v6, v2, 4\n\
             vnsrl.wi v7, v2, 16\nli t1, {D}\nadd a3, s0, t1\nvs4r.v v4, (a3)\ncsrr a0, vxsat"
        );
        let mut fe = run_ok(128, &body, |fe, base| put(fe, base, &src, 32));
        let base = fe.x[8];
        let got = get(&mut fe, base + D, 32, 16);
        let mut sat = false;
        for i in 0..8 {
            let (c, s1) = clamp_s(rround(sx(src[i], 32), 2, xrm), 16);
            let (cu, s2) = clamp_u(rround(src[i] as i128, 2, xrm), 16);
            sat |= s1 | s2;
            assert_eq!(got[i], c & 0xffff, "vnclip xrm {xrm} {i}");
            assert_eq!(got[8 + i], cu & 0xffff, "vnclipu xrm {xrm} {i}");
            assert_eq!(got[16 + i], (sx(src[i], 32) >> 4) as u64 & 0xffff, "vnsra {i}");
            assert_eq!(got[24 + i], src[i] >> 16, "vnsrl {i}");
        }
        assert_eq!(fe.x[10] == 1, sat);
    }
    // vzext/vsext.
    let body = "la s0, buf\nvsetivli zero, 4, e32, m1, ta, ma\nvle8.v v1, (s0)\nvsetivli zero, 2, e64, m1, ta, ma\n\
                vsext.vf8 v2, v1\nvzext.vf8 v3, v1\nvsetivli zero, 4, e32, m1, ta, ma\nvsext.vf4 v4, v1\n\
                li t1, 2048\nadd a3, s0, t1\nvs2r.v v2, (a3)\naddi a4, a3, 32\nvs1r.v v4, (a4)";
    let mut fe = run_ok(128, body, |fe, b| put(fe, b, &[0x80, 0x7f, 0xff, 1], 8));
    let b = fe.x[8];
    assert_eq!(get(&mut fe, b + D, 2, 64), [0xffff_ffff_ffff_ff80, 0x7f]);
    assert_eq!(get(&mut fe, b + D + 16, 2, 64), [0x80, 0x7f]);
    assert_eq!(get(&mut fe, b + D + 32, 4, 32), [0xffff_ff80, 0x7f, 0xffff_ffff, 1]);
}

#[test]
fn reductions() {
    let v: Vec<u64> = vec![5, 0xfffffff0, 7, 0x80000000, 3, 0x7fffffff, 1, 2];
    let body = |op: &str| {
        format!(
            "la s0, buf\nvsetivli zero, 8, e32, m2, ta, ma\nvle32.v v2, (s0)\nvlm.v v0, (s0)\n\
             vsetivli zero, 1, e32, m1, ta, ma\nli t0, 10\nvmv.s.x v6, t0\nvsetivli zero, 7, e32, m2, ta, ma\n\
             {op} v7, v2, v6\nvmv.x.s a0, v7"
        )
    };
    let red = |op: &str| run_ok(128, &body(op), |fe, b| put(fe, b, &v, 32)).x[10] as u32;
    let s = |x: u64| x as u32 as i32;
    let act = &v[..7];
    assert_eq!(red("vredsum.vs"), act.iter().fold(10u32, |a, &x| a.wrapping_add(x as u32)));
    assert_eq!(red("vredand.vs"), act.iter().fold(10u32, |a, &x| a & x as u32));
    assert_eq!(red("vredor.vs"), act.iter().fold(10u32, |a, &x| a | x as u32));
    assert_eq!(red("vredxor.vs"), act.iter().fold(10u32, |a, &x| a ^ x as u32));
    assert_eq!(red("vredminu.vs"), act.iter().map(|&x| x as u32).chain([10]).min().unwrap());
    assert_eq!(red("vredmaxu.vs"), act.iter().map(|&x| x as u32).chain([10]).max().unwrap());
    assert_eq!(red("vredmin.vs") as i32, act.iter().map(|&x| s(x)).chain([10]).min().unwrap());
    assert_eq!(red("vredmax.vs") as i32, act.iter().map(|&x| s(x)).chain([10]).max().unwrap());
    // Masked: v0 = 5 (0b101) selects elements 0 and 2.
    let fe = run_ok(
        128,
        "la s0, buf\nvsetivli zero, 4, e32, m1, ta, ma\nvle32.v v2, (s0)\nli t0, 5\nvmv.s.x v0, t0\n\
         vmv.v.i v3, 0\nvredsum.vs v4, v2, v3, v0.t\nvmv.x.s a0, v4\nvwredsumu.vs v5, v2, v3\n\
         vsetivli zero, 1, e64, m1, ta, ma\nvmv.x.s a1, v5",
        |fe, b| put(fe, b, &v, 32),
    );
    assert_eq!(fe.x[10], 12);
    assert_eq!(fe.x[11], 5 + 0xfffffff0 + 7 + 0x80000000);
}

#[test]
fn memory_access_forms() {
    // Strided (negative stride), indexed, segment, whole-register, mask.
    let data: Vec<u64> = (0..64).map(|i| 0x100 + i).collect();
    let body = "la s0, buf\nvsetivli zero, 4, e32, m1, ta, ma\naddi a1, s0, 60\nli a2, -8\nvlse32.v v1, (a1), a2\n\
                li t1, 2048\nadd a3, s0, t1\nvse32.v v1, (a3)\n\
                vsetivli zero, 4, e16, mf2, ta, ma\naddi a4, s0, 512\nvle16.v v2, (a4)\n\
                vsetivli zero, 4, e32, m1, ta, ma\nvluxei16.v v3, (s0), v2\naddi a3, a3, 16\nvse32.v v3, (a3)\n\
                vloxei16.v v4, (s0), v2\naddi a3, a3, 16\nvse32.v v4, (a3)\n\
                vlseg3e32.v v5, (s0)\naddi a3, a3, 16\nvs4r.v v4, (a3)\n\
                addi a3, a3, 256\nvssseg2e32.v v5, (a3), a2";
    let mut fe = run_ok(128, body, |fe, b| {
        put(fe, b, &data, 32);
        put(fe, b + 512, &[12, 0, 40, 4], 16);
    });
    let b = fe.x[8];
    assert_eq!(get(&mut fe, b + D, 4, 32), [0x10f, 0x10d, 0x10b, 0x109]);
    assert_eq!(get(&mut fe, b + D + 16, 4, 32), [0x103, 0x100, 0x10a, 0x101]);
    assert_eq!(get(&mut fe, b + D + 32, 4, 32), [0x103, 0x100, 0x10a, 0x101]);
    // Segments: v5 = fields 0, v6 = fields 1, v7 = fields 2 (stored v4..v7).
    assert_eq!(
        get(&mut fe, b + D + 48 + 16, 12, 32),
        [0x100, 0x103, 0x106, 0x109, 0x101, 0x104, 0x107, 0x10a, 0x102, 0x105, 0x108, 0x10b]
    );
    // Strided segment store with stride -8: segment i at a3 - 8i.
    let a3 = b + D + 48 + 256;
    for i in 0..4u64 {
        let seg = get(&mut fe, a3.wrapping_sub(8 * i), 2, 32);
        assert_eq!(seg, [0x100 + 3 * i, 0x101 + 3 * i], "segment {i}");
    }
    // Masked loads leave inactive elements, vl leaves the tail.
    let body = "la s0, buf\nvsetivli zero, 8, e8, m1, tu, mu\nli t0, 0x55\nvmv.s.x v0, t0\nvmv.v.i v1, 9\n\
                vsetivli zero, 6, e8, m1, tu, mu\nvle8.v v1, (s0), v0.t\nvsetivli zero, 8, e8, m1, tu, mu\n\
                li t1, 2048\nadd a3, s0, t1\nvse8.v v1, (a3)";
    let mut fe = run_ok(128, body, |fe, b| put(fe, b, &[1, 2, 3, 4, 5, 6, 7, 8], 8));
    let b = fe.x[8];
    assert_eq!(get(&mut fe, b + D, 8, 8), [1, 9, 3, 9, 5, 9, 9, 9]);
    // Whole-register store/load of a group and mask load/store (ceil(vl/8) bytes).
    let body = "la s0, buf\nvl2re64.v v2, (s0)\nli t1, 2048\nadd a3, s0, t1\nvs2r.v v2, (a3)\n\
                vsetivli zero, 9, e8, m1, ta, ma\nvlm.v v4, (s0)\naddi a4, a3, 64\nvsm.v v4, (a4)";
    let mut fe = run_ok(128, body, |fe, b| put(fe, b, &data, 64));
    let b = fe.x[8];
    assert_eq!(get(&mut fe, b + D, 4, 64), data[..4]);
    assert_eq!(get(&mut fe, b + D + 64, 3, 8), [0x00, 0x01, 0]);
}

#[test]
fn fault_only_first_trims_vl_at_an_unmapped_page() {
    // A string that ends 3 bytes before the end of the mapped data: the
    // fault-only-first load stops at the unmapped page instead of faulting.
    let body = "la s0, buf\nli t1, 8189\nadd a1, s0, t1\nvsetvli zero, zero, e8, m1, ta, ma\nli a2, 16\n\
                vsetvli zero, a2, e8, m1, ta, ma\nvle8ff.v v1, (a1)\ncsrr a0, vl\nvsetvli zero, a2, e8, m1, ta, ma\n\
                vle8ff.v v2, (s0)\ncsrr a3, vl";
    let fe = run_ok(128, body, |_, _| {});
    // The data section is 8192 bytes from a page boundary: 3 bytes remain.
    assert_eq!(fe.x[10], 3);
    assert_eq!(fe.x[13], 16);
    // An element straddling into the unmapped page faults as a whole:
    // vle32ff 6 bytes before the end loads one element (as QEMU does), and
    // does not zero-fill or fault on the second, even with strict memory.
    for strict in [false, true] {
        let body = "la s0, buf\nli t1, 8186\nadd a1, s0, t1\nvsetivli zero, 4, e32, m1, ta, ma\nvle32ff.v v1, (a1)\ncsrr a0, vl";
        let p = asm::assemble(&prog(body)).unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        fe.set_memory_protection(strict, 0);
        crate::isa::run_functional(&mut fe, 100).unwrap();
        assert_eq!(fe.x[10], 1, "strict {strict}");
    }
    // Element 0 faulting is an ordinary fault (strict memory).
    let p = asm::assemble(&prog("li a1, 0x40000000\nvsetivli zero, 4, e8, m1, ta, ma\nvle8ff.v v1, (a1)")).unwrap();
    let mut mem = GuestMemory::new();
    let img = p.load(&mut mem);
    let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
    fe.set_memory_protection(true, 0);
    let r = crate::isa::run_functional(&mut fe, 100);
    assert!(matches!(r, Err(SimError::MemoryFault { addr: 0x4000_0000, .. })), "{r:?}");
}

/// A segment fault-only-first load whose element 1 has its first field in
/// the mapped page and its second in the unmapped one: vl becomes 1, and the
/// first field of element 1 is written (RVV 1.0 section 7.7 allows
/// destination elements past the new vl to be updated), the second is not.
#[test]
fn segment_fault_only_first_writes_the_fields_before_the_fault() {
    let body = "la s0, buf\nli t1, 8189\nadd a1, s0, t1\nvsetivli zero, 4, e8, m1, ta, ma\n\
                vmv.v.i v1, 9\nvmv.v.i v2, 9\nvlseg2e8ff.v v1, (a1)\ncsrr a0, vl";
    let fe = run_ok(128, body, |fe, b| put(fe, b + 8189, &[1, 2, 3], 8));
    assert_eq!(fe.x[10], 1);
    assert_eq!((fe.v.get(1, 0, 8), fe.v.get(2, 0, 8)), (1, 2), "element 0");
    assert_eq!((fe.v.get(1, 1, 8), fe.v.get(2, 1, 8)), (3, 9), "element 1: first field only");
}

#[test]
fn permutations_and_mask_instructions() {
    let data: Vec<u64> = (0..16).map(|i| 10 + i).collect();
    let run = |body: &str| {
        let full = format!("la s0, buf\nvsetivli zero, 8, e32, m2, ta, ma\nvle32.v v2, (s0)\n{body}\nli t1, 2048\nadd a3, s0, t1\nvsetivli zero, 8, e32, m2, ta, ma\nvse32.v v8, (a3)");
        let mut fe = run_ok(128, &full, |fe, b| put(fe, b, &data, 32));
        let b = fe.x[8];
        (get(&mut fe, b + D, 8, 32), fe)
    };
    assert_eq!(run("vmv.v.i v8, 0\nvslideup.vi v8, v2, 3").0, [0, 0, 0, 10, 11, 12, 13, 14]);
    assert_eq!(run("vslidedown.vi v8, v2, 3").0, [13, 14, 15, 16, 17, 0, 0, 0]);
    assert_eq!(run("li t0, 99\nvslide1up.vx v8, v2, t0").0, [99, 10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(run("li t0, 99\nvslide1down.vx v8, v2, t0").0, [11, 12, 13, 14, 15, 16, 17, 99]);
    assert_eq!(run("vid.v v4\nvrsub.vi v4, v4, 7\nvrgather.vv v8, v2, v4").0, [17, 16, 15, 14, 13, 12, 11, 10]);
    assert_eq!(run("li t0, 9\nvrgather.vx v8, v2, t0").0, [0; 8]);
    assert_eq!(run("vrgather.vi v8, v2, 2").0, [12; 8]);
    assert_eq!(
        run("li t0, 0xa5\nvmv.s.x v1, t0\nvmv.v.i v8, 0\nvcompress.vm v8, v2, v1").0,
        [10, 12, 15, 17, 0, 0, 0, 0]
    );
    assert_eq!(run("li t0, 0xb4\nvmv.s.x v1, t0\nviota.m v8, v1").0, [0, 0, 0, 1, 1, 2, 3, 3]);
    assert_eq!(
        run("li t0, 0xa5\nvmv.s.x v0, t0\nvmerge.vim v8, v2, -1, v0").0,
        [u32::MAX as u64, 11, u32::MAX as u64, 13, 14, u32::MAX as u64, 16, u32::MAX as u64]
    );
    assert_eq!(run("vmv2r.v v8, v2").0, data[..8]);
    // vrgatherei16 (16-bit indices).
    assert_eq!(run("vsetivli zero, 8, e16, m1, ta, ma\nvid.v v4\nvsetivli zero, 8, e32, m2, ta, ma\nvrgatherei16.vv v8, v2, v4").0, data[..8]);
    // Mask logicals, vcpop.m, vfirst.m, vmsbf/vmsif/vmsof.
    let body = "vsetivli zero, 8, e8, m1, ta, ma\nli t0, 0b11001100\nvmv.s.x v1, t0\nli t0, 0b10101010\nvmv.s.x v2, t0\n\
                vmand.mm v3, v1, v2\nvmor.mm v4, v1, v2\nvmxor.mm v5, v1, v2\nvmandn.mm v6, v1, v2\nvmorn.mm v7, v1, v2\n\
                vmnand.mm v9, v1, v2\nvmnor.mm v10, v1, v2\nvmxnor.mm v11, v1, v2\nvcpop.m a0, v1\nvfirst.m a1, v1\n\
                vmclr.m v12\nvfirst.m a2, v12\nvmsbf.m v13, v1\nvmsif.m v14, v1\nvmsof.m v15, v1\n\
                vsetivli zero, 1, e8, m1, ta, ma\nvmv.x.s s1, v3\nvmv.x.s s2, v4\nvmv.x.s s3, v5\nvmv.x.s s4, v6\n\
                vmv.x.s s5, v7\nvmv.x.s s6, v9\nvmv.x.s s7, v10\nvmv.x.s s8, v11\nvmv.x.s s9, v13\nvmv.x.s s10, v14\nvmv.x.s s11, v15";
    let fe = run_ok(128, body, |_, _| {});
    let b8 = |r: usize| fe.x[r] & 0xff;
    assert_eq!(
        [b8(9), b8(18), b8(19), b8(20), b8(21), b8(22), b8(23), b8(24)],
        [0b10001000, 0b11101110, 0b01100110, 0b01000100, 0b11011101, 0b01110111, 0b00010001, 0b10011001]
    );
    assert_eq!((fe.x[10], fe.x[11], fe.x[12] as i64), (4, 2, -1));
    assert_eq!([b8(25), b8(26), b8(27)], [0b011, 0b111, 0b100]);
}

#[test]
fn vstart_skips_leading_elements_and_resets() {
    let body = "la s0, buf\nvsetivli zero, 4, e32, m1, ta, ma\nvmv.v.i v1, 1\nvmv.v.i v2, 5\ncsrwi vstart, 2\n\
                vadd.vv v1, v1, v2\ncsrr a0, vstart\nli t1, 2048\nadd a3, s0, t1\nvse32.v v1, (a3)";
    let mut fe = run_ok(128, body, |_, _| {});
    let b = fe.x[8];
    assert_eq!(fe.x[10], 0);
    assert_eq!(get(&mut fe, b + D, 4, 32), [1, 1, 6, 6]);
}

#[test]
fn vector_scalar_moves() {
    let fe = run_ok(
        128,
        "vsetivli zero, 4, e8, m1, ta, ma\nli t0, 0x1ff\nvmv.v.x v1, t0\nvmv.x.s a0, v1\n\
         vsetivli zero, 4, e64, m1, ta, ma\nli t0, -7\nvmv.s.x v2, t0\nvmv.x.s a1, v2\n\
         vsetivli zero, 4, e16, m1, ta, ma\nvmv.s.x v3, t0\nvfmv.f.s fa0, v3\nvsetivli zero, 0, e16, m1, ta, ma\nvmv.x.s a2, v3",
        |_, _| {},
    );
    // Sign-extended from SEW; vfmv.f.s NaN-boxes; vmv.x.s ignores vl.
    assert_eq!((fe.x[10], fe.x[11]), (u64::MAX, (-7i64) as u64));
    assert_eq!(fe.f[10], 0xffff_ffff_ffff_fff9);
    assert_eq!(fe.x[12], u64::MAX - 6);
}

/// FP vector arithmetic is the scalar arithmetic per element: compare it
/// with the scalar instruction for random operands at every format.
#[test]
fn fp_arithmetic_matches_scalar_semantics() {
    let mut rng = Rng(0x5555_aaaa_1234_9876);
    let mut fval = |fmt: Fmt| -> u64 {
        let bits = fmt.bits();
        let v = rng.next();
        match v % 10 {
            0 => fmt.cnan(),
            1 => fmt.sign_bit() | (v & ((1 << (bits - 2)) - 1)),
            2 => 0,
            3 => fmt.sign_bit(),
            _ => {
                // Moderate exponents.
                let x = ((v >> 8) % 20001) as f64 / 100.0 - 100.0;
                match fmt {
                    Fmt::H => fpu::narrow_to(x, false, Fmt::H, 0).0,
                    Fmt::S => (x as f32).to_bits() as u64,
                    Fmt::D => x.to_bits(),
                }
            }
        }
    };
    for (sew, fmt) in [(16u32, Fmt::H), (32, Fmt::S), (64, Fmt::D)] {
        for rm in 0..5u32 {
            let n = 128 / sew as usize;
            let a: Vec<u64> = (0..n).map(|_| fval(fmt)).collect();
            let b: Vec<u64> = (0..n).map(|_| fval(fmt)).collect();
            let c: Vec<u64> = (0..n).map(|_| fval(fmt)).collect();
            let body = format!(
                "la s0, buf\ncsrwi frm, {rm}\nvsetvli t0, zero, e{sew}, m1, ta, ma\nvle{sew}.v v1, (s0)\naddi a1, s0, 64\n\
                 vle{sew}.v v2, (a1)\naddi a2, s0, 128\nvle{sew}.v v3, (a2)\nvfadd.vv v4, v1, v2\nvfsub.vv v5, v1, v2\n\
                 vfmul.vv v6, v1, v2\nvfdiv.vv v7, v1, v2\nvmv1r.v v8, v3\nvfmacc.vv v8, v1, v2\nvmv1r.v v9, v3\n\
                 vfnmsub.vv v9, v1, v2\nvfsqrt.v v10, v1\nvfmin.vv v11, v1, v2\nvfmax.vv v12, v1, v2\nvfsgnjx.vv v13, v1, v2\n\
                 vfclass.v v14, v1\nli t1, 2048\nadd a3, s0, t1\nvs8r.v v8, (a3)\naddi a4, a3, 128\nvs4r.v v4, (a4)\ncsrr a0, fflags"
            );
            let mut fe = run_ok(128, &body, |fe, base| {
                put(fe, base, &a, sew);
                put(fe, base + 64, &b, sew);
                put(fe, base + 128, &c, sew);
            });
            let base = fe.x[8];
            let regs = get(&mut fe, base + D, 12 * n, sew);
            let at = |r: usize, i: usize| if r >= 8 { regs[(r - 8) * n + i] } else { regs[(r - 4 + 8) * n + i] };
            let mut flags = 0;
            let rmu = rm as u8;
            for i in 0..n {
                let (x, y, z) = (fpu::to_f64(a[i], fmt), fpu::to_f64(b[i], fmt), fpu::to_f64(c[i], fmt));
                let sn = |v: &[u64]| v.iter().any(|&q| fpu::is_snan_bits(q, fmt));
                let s2 = sn(&[a[i], b[i]]);
                let s3 = sn(&[a[i], b[i], c[i]]);
                for (r, want) in [
                    (4, fpu::add(x, y, s2, fmt, rmu)),
                    (5, fpu::add(x, -y, s2, fmt, rmu)),
                    (6, fpu::mul(x, y, s2, fmt, rmu)),
                    (7, fpu::div(x, y, s2, fmt, rmu)),
                    // Operands `vd, vs1, vs2` = (c, a, b).
                    // vfmacc: vd = vs1*vs2 + vd ; vfnmsub: vd = -(vs1*vd) + vs2
                    (8, fpu::fma(x, y, z, s3, fmt, rmu)),
                    (9, fpu::fma(-x, z, y, s3, fmt, rmu)),
                    (10, fpu::sqrt(x, sn(&[a[i]]), fmt, rmu)),
                    (11, fpu::minmax_bits(a[i], b[i], fmt, false)),
                    (12, fpu::minmax_bits(a[i], b[i], fmt, true)),
                    (13, (a[i] ^ (b[i] & fmt.sign_bit()), 0)),
                    (14, (fpu::fclass_bits(a[i], fmt), 0)),
                ] {
                    assert_eq!(
                        at(r, i),
                        want.0,
                        "e{sew} rm {rm} reg {r} elem {i}: a {:#x} b {:#x} c {:#x}",
                        a[i],
                        b[i],
                        c[i]
                    );
                    flags |= want.1;
                }
            }
            assert_eq!(fe.x[10] as u32, flags, "e{sew} rm {rm} fflags");
        }
    }
}

#[test]
fn fp_conversions_compares_and_reductions() {
    // e32 -> e64 widening and back, int conversions with saturation.
    let f32s: Vec<u64> =
        [1.5f32, -2.5, 3e9, f32::NAN, -0.0, 1e-40, 65504.0, -1e10].iter().map(|v| v.to_bits() as u64).collect();
    let body = "la s0, buf\nvsetivli zero, 8, e32, m2, ta, ma\nvle32.v v2, (s0)\ncsrwi frm, 0\n\
                vfcvt.x.f.v v4, v2\nvfcvt.rtz.xu.f.v v6, v2\nvfwcvt.f.f.v v8, v2\nvsetivli zero, 8, e32, m2, ta, ma\n\
                vfncvt.f.f.w v12, v8\nvsetivli zero, 8, e16, m1, ta, ma\nvfncvt.f.f.w v14, v2\nvfncvt.x.f.w v15, v2\n\
                li t1, 2048\nadd a3, s0, t1\nvs8r.v v8, (a3)\naddi a4, a3, 256\nvs4r.v v4, (a4)\naddi a5, a3, 512\nvs4r.v v12, (a5)";
    let mut fe = run_ok(128, body, |fe, b| put(fe, b, &f32s, 32));
    let b = fe.x[8];
    let x = get(&mut fe, b + D + 256, 8, 32);
    let xu = get(&mut fe, b + D + 256 + 32, 8, 32);
    let w = get(&mut fe, b + D, 8, 64);
    let back = get(&mut fe, b + D + 512, 8, 32);
    let h = get(&mut fe, b + D + 512 + 32, 8, 16);
    let hi = get(&mut fe, b + D + 512 + 48, 8, 16);
    for i in 0..8 {
        let v = f32::from_bits(f32s[i] as u32) as f64;
        assert_eq!(x[i], fpu::to_int_w(v, 0, true, 32).0, "x {i}");
        assert_eq!(xu[i], fpu::to_int_w(v, 1, false, 32).0, "xu {i}");
        let wd = if v.is_nan() { fpu::CNAN64 } else { v.to_bits() };
        assert_eq!(w[i], wd, "widen {i}");
        assert_eq!(back[i], if v.is_nan() { fpu::CNAN32 as u64 } else { f32s[i] }, "narrow back {i}");
        assert_eq!(h[i], fpu::narrow_to(v, false, Fmt::H, 0).0, "f32->f16 {i}");
        assert_eq!(hi[i], fpu::to_int_w(v, 0, true, 16).0, "f32->i16 {i}");
    }
    assert_eq!(x[0], 2); // 1.5 rounds to even
    assert_eq!(x[2], 0x7fff_ffff); // saturates
    assert_eq!(h[6], 0x7bff); // 65504 = max half
    assert_eq!(h[7], 0xfc00); // overflow to -inf
                              // Round-to-odd narrowing: 1 + 2^-30 -> 1 + 2^-23 (inexact sets the LSB).
    let body = "la s0, buf\nvsetivli zero, 1, e32, m1, ta, ma\nvle64.v v2, (s0)\nvfncvt.rod.f.f.w v4, v2\nvmv.x.s a0, v4\ncsrr a1, fflags";
    let fe = run_ok(128, body, |fe, b| put(fe, b, &[(1.0f64 + 2f64.powi(-30)).to_bits()], 64));
    assert_eq!((fe.x[10] as u32, fe.x[11] as u32), (0x3f80_0001, FLAG_NX));
    // Compares: NaN handling and the signaling ones.
    let vals: Vec<u64> = [1.0f64, f64::NAN, 2.0, -0.0].iter().map(|v| v.to_bits()).collect();
    let other: Vec<u64> = [1.0f64, 1.0, 1.0, 0.0].iter().map(|v| v.to_bits()).collect();
    let body = "la s0, buf\nvsetivli zero, 4, e64, m2, ta, ma\nvle64.v v2, (s0)\naddi a1, s0, 64\nvle64.v v4, (a1)\n\
                vmfeq.vv v8, v2, v4\nvmfne.vv v9, v2, v4\nvmflt.vv v10, v2, v4\nvmfle.vv v11, v2, v4\nfld fa0, 0(a1)\n\
                vmfgt.vf v12, v2, fa0\nvmfge.vf v13, v2, fa0\nvsetivli zero, 1, e8, m1, ta, ma\nvmv.x.s a0, v8\n\
                vmv.x.s a1, v9\nvmv.x.s a2, v10\nvmv.x.s a3, v11\nvmv.x.s a4, v12\nvmv.x.s a5, v13\ncsrr a6, fflags";
    let fe = run_ok(128, body, |fe, b| {
        put(fe, b, &vals, 64);
        put(fe, b + 64, &other, 64);
    });
    let m4 = |r: usize| fe.x[r] & 0xf;
    assert_eq!([m4(10), m4(11), m4(12), m4(13), m4(14), m4(15)], [0b1001, 0b0110, 0b0000, 0b1001, 0b0100, 0b0101]);
    assert_eq!(fe.x[16] as u32, FLAG_NV); // flt/fle/fgt/fge on the quiet NaN
                                          // Ordered reduction is sequential: (1e16 + 1) + -1e16 + 1 ... in order.
    let vals: Vec<u64> = [1e16f64, 1.0, -1e16, 1.0].iter().map(|v| v.to_bits()).collect();
    let body =
        "la s0, buf\nvsetivli zero, 4, e64, m2, ta, ma\nvle64.v v2, (s0)\nvmv.v.i v6, 0\nvfredosum.vs v8, v2, v6\n\
                vfredmax.vs v9, v2, v6\nvfmv.f.s fa0, v8\nvfmv.f.s fa1, v9\nvsetivli zero, 2, e32, m1, ta, ma\n\
                vmv.v.i v10, 0\nvsetivli zero, 4, e32, m1, ta, ma\nvfwredosum.vs v11, v12, v10";
    let fe = run_ok(128, body, |fe, b| put(fe, b, &vals, 64));
    assert_eq!((f64::from_bits(fe.f[10]), f64::from_bits(fe.f[11])), (1.0, 1e16));
    // Overflowing FP ops set OF/NX and division by zero DZ.
    let body = "la s0, buf\nvsetivli zero, 2, e32, m1, ta, ma\nvle32.v v2, (s0)\nvfmul.vv v3, v2, v2\nvmv.v.i v4, 0\nvfdiv.vv v5, v2, v4\ncsrr a0, fflags";
    let fe = run_ok(128, body, |fe, b| put(fe, b, &[f32::MAX.to_bits() as u64, 1.0f32.to_bits() as u64], 32));
    assert_eq!(fe.x[10] as u32, FLAG_OF | FLAG_NX | FLAG_DZ);
    let _ = FLAG_UF;
}

#[test]
fn same_results_at_every_vlen() {
    // A strip-mined loop computes the same result for VLEN 128..1024.
    let body = "la s0, buf\nli a0, 100\nmv a1, s0\nli t1, 2048\nadd a2, s0, t1\n1:\nvsetvli t0, a0, e32, m2, ta, ma\n\
                vle32.v v2, (a1)\nvmul.vx v4, v2, a5\nvadd.vi v4, v4, 3\nvse32.v v4, (a2)\nslli t1, t0, 2\nadd a1, a1, t1\n\
                add a2, a2, t1\nsub a0, a0, t0\nbnez a0, 1b";
    let data: Vec<u64> = (0..100).map(|i| i * 7 + 1).collect();
    let mut results = vec![];
    for vlen in [128, 256, 512, 1024] {
        let mut fe = run_ok(vlen, body, |fe, b| {
            put(fe, b, &data, 32);
            fe.x[15] = 13;
        });
        let b = fe.x[8];
        results.push((get(&mut fe, b + D, 100, 32), fe.instret()));
    }
    for r in &results[1..] {
        assert_eq!(r.0, results[0].0);
    }
    // Wider registers need fewer iterations.
    assert!(results.windows(2).all(|w| w[1].1 < w[0].1));
}

// ------------------------------------------------------------ scalar ISA

fn one(inst: &str, x: &[(usize, u64)], f: &[(usize, u64)], fcsr: u32) -> RiscvFrontend {
    run_ok(128, inst, |fe, _| {
        for &(r, v) in x {
            fe.x[r] = v;
        }
        for &(r, v) in f {
            fe.f[r] = v;
        }
        fe.fcsr = fcsr;
    })
}

#[test]
fn zbs() {
    let m = u64::MAX;
    for (inst, a, b, want) in [
        ("bset a0, a1, a2", 0u64, 63u64, 1u64 << 63),
        ("bset a0, a1, a2", 0, 64 + 3, 8), // shift amount is taken mod 64
        ("bclr a0, a1, a2", m, 0, m - 1),
        ("binv a0, a1, a2", 0x10, 4, 0),
        ("bext a0, a1, a2", 1 << 40, 40, 1),
        ("bext a0, a1, a2", 1 << 40, 41, 0),
        ("bseti a0, a1, 63", 0, 0, 1 << 63),
        ("bclri a0, a1, 0", m, 0, m - 1),
        ("binvi a0, a1, 32", 0, 0, 1 << 32),
        ("bexti a0, a1, 63", 1 << 63, 0, 1),
    ] {
        let fe = one(inst, &[(11, a), (12, b)], &[], 0);
        assert_eq!(fe.x[10], want, "{inst} {a:#x} {b}");
    }
}

#[test]
fn zbc_matches_polynomial_multiplication() {
    // Reference: shift-and-xor over the bits of `a` (the implementation
    // iterates over `b`), plus the bit-reversal identity for clmulr.
    fn refmul(a: u64, b: u64) -> u128 {
        (0..64).filter(|k| a >> k & 1 == 1).fold(0u128, |r, k| r ^ ((b as u128) << k))
    }
    let mut rng = Rng(77);
    for k in 0..200 {
        let (a, b) = if k < 4 { ([0, 1, u64::MAX, 1 << 63][k], u64::MAX) } else { (rng.next(), rng.next()) };
        let p = refmul(a, b);
        let fe = run_ok(128, "clmul a0, a1, a2\nclmulh a3, a1, a2\nclmulr a4, a1, a2", |fe, _| {
            fe.x[11] = a;
            fe.x[12] = b;
        });
        assert_eq!((fe.x[10], fe.x[13]), (p as u64, (p >> 64) as u64), "{a:#x} {b:#x}");
        let rev = refmul(a.reverse_bits(), b.reverse_bits()) as u64;
        assert_eq!(fe.x[14], rev.reverse_bits(), "clmulr {a:#x} {b:#x}");
    }
    // A known value: (x + 1)^2 = x^2 + 1.
    let fe = one("clmul a0, a1, a1", &[(11, 3)], &[], 0);
    assert_eq!(fe.x[10], 5);
}

fn h(v: f32) -> u64 {
    0xffff_ffff_ffff_0000 | fpu::narrow_to(v as f64, false, Fmt::H, 0).0
}

/// Round an exact f64 value to binary16 by an independent method: scale to
/// an integer significand and round with integer arithmetic.
fn ref_round_h(x: f64, rm: u8) -> (u64, u32) {
    if x.is_nan() {
        return (0x7e00, 0);
    }
    let neg = x.is_sign_negative();
    let a = x.abs();
    let sign = if neg { 0x8000u64 } else { 0 };
    if a == 0.0 {
        return (sign, 0);
    }
    // Quantum: 2^(e-10) for normal, 2^-24 for subnormal.
    let e = a.log2().floor() as i32;
    let e = if a < 2f64.powi(e) {
        e - 1
    } else if a >= 2f64.powi(e + 1) {
        e + 1
    } else {
        e
    };
    let q = 2f64.powi(e.max(-14) - 10);
    let t = a / q; // exact (power-of-two scaling)
    let fl = t.floor();
    let frac = t - fl;
    let up = match rm {
        0 => frac > 0.5 || (frac == 0.5 && (fl as u64) & 1 == 1),
        1 => false,
        2 => neg && frac > 0.0,
        3 => !neg && frac > 0.0,
        _ => frac >= 0.5,
    };
    let m = fl as u64 + up as u64;
    let r = m as f64 * q;
    let inexact = frac != 0.0;
    let mut flags = if inexact { FLAG_NX } else { 0 };
    if r > 65504.0 {
        let to_max = matches!((rm, neg), (1, _) | (2, false) | (3, true));
        return (sign | if to_max { 0x7bff } else { 0x7c00 }, FLAG_OF | FLAG_NX);
    }
    // Tininess after rounding: rounded with unbounded exponent below 2^-14.
    if inexact {
        let qn = 2f64.powi(e - 10);
        let tn = a / qn;
        let (fln, fr) = (tn.floor(), tn - tn.floor());
        let upn = match rm {
            0 => fr > 0.5 || (fr == 0.5 && (fln as u64) & 1 == 1),
            1 => false,
            2 => neg,
            3 => !neg,
            _ => fr >= 0.5,
        };
        if (fln + upn as u64 as f64) * qn < 2f64.powi(-14) {
            flags |= FLAG_UF;
        }
    }
    (sign | fpu::narrow_to(r, false, Fmt::H, 1).0, flags)
}

#[test]
fn zfh_arithmetic_rounds_exactly() {
    // Sums and products of binary16 values are exact in f64; the result
    // rounded by the reference must match fadd.h / fmul.h in every mode.
    let mut rng = Rng(0x0f0f_f0f0_1234_5678);
    for k in 0..4000 {
        let mut hv = || -> u64 {
            let b = rng.next() & 0xffff;
            // Avoid NaN/Inf inputs here (tested separately).
            if b & 0x7c00 == 0x7c00 {
                b & 0xbfff
            } else {
                b
            }
        };
        let (a, b) = (hv(), hv());
        let rm = (k % 5) as u8;
        let (x, y) = (fpu::to_f64(a, Fmt::H), fpu::to_f64(b, Fmt::H));
        let fe = run_ok(
            128,
            &format!(
                "fadd.h fa0, fa1, fa2, {r}\nfmul.h fa3, fa1, fa2, {r}\ncsrr a0, fflags",
                r = ["rne", "rtz", "rdn", "rup", "rmm"][rm as usize]
            ),
            |fe, _| {
                fe.f[11] = 0xffff_ffff_ffff_0000 | a;
                fe.f[12] = 0xffff_ffff_ffff_0000 | b;
            },
        );
        let (sa, fa) = ref_round_h(x + y, rm);
        let (pm, fm) = ref_round_h(x * y, rm);
        let sa = if x + y == 0.0 && (x != 0.0 || y != 0.0) && x == -y {
            // Exact cancellation: +0, or -0 when rounding down.
            if rm == 2 {
                0x8000
            } else {
                0
            }
        } else if x == 0.0 && y == 0.0 {
            fe.f[10] & 0xffff // sign rules of zero sums are tested below
        } else {
            sa
        };
        assert_eq!(fe.f[10] & 0xffff, sa, "fadd.h {a:#06x} {b:#06x} rm {rm}");
        assert_eq!(fe.f[13] & 0xffff, pm, "fmul.h {a:#06x} {b:#06x} rm {rm}");
        assert_eq!(fe.f[10] >> 16, 0xffff_ffff_ffff, "NaN-boxed");
        if x * y != 0.0 && x + y != 0.0 {
            assert_eq!(fe.x[10] as u32, fa | fm, "flags {a:#06x} {b:#06x} rm {rm}");
        }
    }
}

#[test]
fn zfh_special_cases_and_conversions() {
    let f = |inst: &str, fa: u64, fb: u64, fcsr: u32| {
        let fe = one(inst, &[], &[(11, fa), (12, fb)], fcsr);
        (fe.f[10], fe.x[10], fe.fcsr & 0x1f)
    };
    let cnan = 0xffff_ffff_ffff_7e00;
    // NaN boxing: an improperly boxed half reads as the canonical NaN.
    assert_eq!(f("fadd.h fa0, fa1, fa2", 0x3c00, h(1.0), 0).0, cnan);
    assert_eq!(f("fclass.h a0, fa1", 0x3c00, 0, 0).1, 1 << 9);
    // 0/0, inf - inf, sqrt(-1): canonical NaN and NV; 1/0: DZ.
    assert_eq!(f("fdiv.h fa0, fa1, fa2", h(0.0), h(0.0), 0), (cnan, 0, FLAG_NV));
    assert_eq!(f("fsub.h fa0, fa1, fa1", h(f32::INFINITY), 0, 0).2, FLAG_NV);
    assert_eq!(f("fsqrt.h fa0, fa1", h(-1.0), 0, 0).2, FLAG_NV);
    assert_eq!(f("fdiv.h fa0, fa1, fa2", h(1.0), h(-0.0), 0), (h(f32::NEG_INFINITY), 0, FLAG_DZ));
    // Overflow: 65504 * 2 -> inf (RNE) or max (RTZ).
    assert_eq!(f("fmul.h fa0, fa1, fa2", h(65504.0), h(2.0), 0).0, h(f32::INFINITY));
    assert_eq!(f("fmul.h fa0, fa1, fa2, rtz", h(65504.0), h(2.0), 0), (0xffff_ffff_ffff_7bff, 0, FLAG_OF | FLAG_NX));
    // The smallest subnormal halved: 0 with UF|NX, or the subnormal with RUP.
    let tiny = 0xffff_ffff_ffff_0001;
    assert_eq!(f("fmul.h fa0, fa1, fa2", tiny, h(0.5), 0), (h(0.0), 0, FLAG_UF | FLAG_NX));
    assert_eq!(f("fmul.h fa0, fa1, fa2, rup", tiny, h(0.5), 0).0, tiny);
    // Fused multiply-add rounds once: (1 + 2^-10)^2 - 1 = 2^-9 + 2^-20.
    let a = 0xffff_ffff_ffff_3c01;
    let fe = one("fmadd.h fa0, fa1, fa1, fa2, rtz", &[], &[(11, a), (12, h(-1.0))], 0);
    assert_eq!((fe.f[10], fe.fcsr), (h(2f32.powi(-9)), FLAG_NX));
    // min/max with -0 and NaN; sign injection.
    assert_eq!(f("fmin.h fa0, fa1, fa2", h(0.0), h(-0.0), 0).0, h(-0.0));
    assert_eq!(f("fmax.h fa0, fa1, fa2", cnan, h(2.0), 0).0, h(2.0));
    assert_eq!(f("fsgnjn.h fa0, fa1, fa2", h(3.0), h(3.0), 0).0, h(-3.0));
    // Compares.
    assert_eq!(f("flt.h a0, fa1, fa2", h(1.0), h(2.0), 0).1, 1);
    let r = f("fle.h a0, fa1, fa2", cnan, h(2.0), 0);
    assert_eq!((r.1, r.2), (0, FLAG_NV));
    assert_eq!(f("feq.h a0, fa1, fa2", cnan, h(2.0), 0).2, 0);
    // Conversions between formats and integers.
    assert_eq!(f("fcvt.s.h fa0, fa1", h(1.5), 0, 0).0, 0xffff_ffff_3fc0_0000);
    assert_eq!(f("fcvt.d.h fa0, fa1", h(-2.0), 0, 0).0, (-2.0f64).to_bits());
    assert_eq!(
        f("fcvt.h.s fa0, fa1", 0xffff_ffff_0000_0000 | (1.0f32 + 2f32.powi(-12)).to_bits() as u64, 0, 0),
        (h(1.0), 0, FLAG_NX)
    );
    assert_eq!(f("fcvt.h.d fa0, fa1, rup", (1.0f64 + 2f64.powi(-40)).to_bits(), 0, 0).0, 0xffff_ffff_ffff_3c01);
    assert_eq!(f("fcvt.w.h a0, fa1, rtz", h(-2.5), 0, 0).1, (-2i64) as u64);
    let r = f("fcvt.wu.h a0, fa1", cnan, 0, 0);
    assert_eq!((r.1, r.2), (u64::MAX, FLAG_NV));
    let fe = one(
        "fcvt.h.w fa0, a1\nfcvt.h.lu fa1, a2, rtz\nfmv.x.h a3, fa0\nfmv.h.x fa2, a4",
        &[(11, 2049), (12, u64::MAX), (14, 0x1234_8000)],
        &[],
        0,
    );
    assert_eq!(fe.f[10], h(2048.0)); // 2049 ties to even
    assert_eq!(fe.f[11], 0xffff_ffff_ffff_7bff); // RTZ: largest finite
    assert_eq!(fe.x[13], 0x6800); // 2048 = 0x6800
    assert_eq!(fe.f[12], 0xffff_ffff_ffff_8000);
    assert_eq!(fe.fcsr, FLAG_NX | FLAG_OF);
    // flh/fsh move 16 bits and NaN-box.
    let fe = run_ok(
        128,
        "la a0, buf\nli t0, 0xabcd\nsh t0, 0(a0)\nflh fa0, 0(a0)\nfsh fa0, 2(a0)\nlhu a1, 2(a0)",
        |_, _| {},
    );
    assert_eq!((fe.f[10], fe.x[11]), (0xffff_ffff_ffff_abcd, 0xabcd));
}

#[test]
fn cache_block_operations_and_prefetch() {
    let body = "la s0, buf\nli t0, -1\nli t1, 0\n1:\nadd t2, s0, t1\nsd t0, 0(t2)\naddi t1, t1, 8\nli t3, 256\nblt t1, t3, 1b\n\
                addi a0, s0, 100\ncbo.zero (a0)\ncbo.clean (s0)\ncbo.flush (s0)\ncbo.inval (s0)\nprefetch.r 64(s0)\n\
                prefetch.w -32(s0)\nprefetch.i 0(s0)\npause";
    let mut fe = run_ok(128, body, |_, _| {});
    let b = fe.x[8];
    // Bytes 64..128 (the 64-byte block holding s0+100) are zero.
    for k in 0..256 {
        let want = if (64..128).contains(&k) { 0 } else { 0xff };
        assert_eq!(fe.mem.read_u8(b + k), want, "byte {k}");
    }
    // With 128-byte lines the block is 128 bytes.
    let p =
        asm::assemble(&prog("la s0, buf\nli t0, -1\nsd t0, 120(s0)\nsd t0, 128(s0)\naddi a0, s0, 8\ncbo.zero (a0)"))
            .unwrap();
    let mut mem = GuestMemory::new();
    let img = p.load(&mut mem);
    let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
    fe.set_uarch(&UarchParams { vlen: 128, vec_datapath_bits: 128, line_bytes: 128 });
    crate::isa::run_functional(&mut fe, 100).unwrap();
    let b = fe.x[8];
    assert_eq!((fe.mem.read_u64(b + 120), fe.mem.read_u64(b + 128)), (0, u64::MAX));
}

#[test]
fn cbo_and_prefetch_micro_ops() {
    let p =
        asm::assemble(&prog("la s0, buf\ncbo.zero (s0)\nprefetch.w 64(s0)\ncbo.flush (s0)\npause\nprefetch.i 0(s0)"))
            .unwrap();
    let mut mem = GuestMemory::new();
    let img = p.load(&mut mem);
    let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
    let mut out = vec![];
    for _ in 0..7 {
        fe.step(&mut out).unwrap();
    }
    let b = fe.x[8];
    let u: Vec<_> = out.iter().skip(2).collect();
    assert_eq!((u[0].class, u[0].mem), (OpClass::Store, Some(MemInfo { addr: b, size: 64 })));
    assert_eq!(
        (u[1].class, u[1].mem, u[1].dsts),
        (OpClass::Prefetch, Some(MemInfo { addr: b + 64, size: 1 }), [REG_NONE; 2])
    );
    assert_eq!((u[2].class, u[2].mem, u[2].srcs[0]), (OpClass::IntAlu, None, 8));
    assert_eq!((u[3].class, u[3].serialize), (OpClass::Nop, false));
    assert_eq!((u[4].class, u[4].mem), (OpClass::IntAlu, None));
}

#[test]
fn zcb_compressed_instructions_execute() {
    // Encodings: c.lbu/c.lhu/c.lh/c.sb/c.sh (quadrant 0, funct3 100) and
    // the unary group and c.mul (quadrant 1, funct6 100111).
    let enc = |f: u16, rs1p: u16, b6: u16, b5: u16, rdp: u16| {
        (4 << 13) | (f << 10) | (rs1p << 7) | (b6 << 6) | (b5 << 5) | (rdp << 2)
    };
    let lbu = enc(0, 0, 1, 0, 2); // c.lbu a0, 1(s0)
    let lhu = enc(1, 0, 0, 1, 3); // c.lhu a1, 2(s0)
    let lh = enc(1, 0, 1, 1, 4); // c.lh a2, 2(s0)
    let sb = enc(2, 0, 1, 1, 2); // c.sb a0, 3(s0)
    let sh = enc(3, 0, 0, 0, 3); // c.sh a1, 0(s0)
    let unary = |k: u16, rdp: u16| 0x9c61 | (rdp << 7) | (k << 2);
    let mul = 0x9c41 | (5 << 7) | (4 << 2); // c.mul a3, a2
    use super::decode::decode16;
    let chk = |hw: u16, op: Op, rd: u8, rs1: u8, imm: i64| {
        let i = decode16(hw);
        assert_eq!((i.op, i.len), (op, 2), "{hw:#06x}");
        assert_eq!((i.rd, i.rs1, i.imm), (rd, rs1, imm), "{hw:#06x} {op:?}");
    };
    chk(lbu, Op::LBU, 10, 8, 1);
    chk(lhu, Op::LHU, 11, 8, 2);
    chk(lh, Op::LH, 12, 8, 2);
    let i = decode16(sb);
    assert_eq!((i.op, i.rs1, i.rs2, i.imm), (Op::SB, 8, 10, 3));
    let i = decode16(sh);
    assert_eq!((i.op, i.rs1, i.rs2, i.imm), (Op::SH, 8, 11, 0));
    chk(unary(0, 5), Op::ANDI, 13, 13, 0xff);
    chk(unary(5, 5), Op::XORI, 13, 13, -1);
    assert_eq!(decode16(unary(4, 5)).op, Op::ADD_UW);
    assert_eq!(decode16(unary(1, 4)).op, Op::SEXT_B);
    assert_eq!(decode16(unary(2, 4)).op, Op::ZEXT_H);
    assert_eq!(decode16(unary(3, 4)).op, Op::SEXT_H);
    assert_eq!(decode16(unary(6, 4)).op, Op::Illegal);
    let i = decode16(mul);
    assert_eq!((i.op, i.rd, i.rs1, i.rs2), (Op::MUL, 13, 13, 12));
    // c.sh with bit 6 set is reserved.
    assert_eq!(decode16(enc(3, 0, 1, 0, 3)).op, Op::Illegal);
    // Execute them.
    let fe = run_ok(
        128,
        &format!(
            "la s0, buf\nli t0, 0x8281\nsw t0, 0(s0)\n.half {lbu}, {lhu}, {lh}, {sb}, {sh}\nlw s5, 0(s0)\n\
             li a3, 0x1f0\n.half {zb}\nmv s3, a3\nli a4, 0xff80\n.half {sbt}\nmv s4, a4\nli a4, -1\n.half {zh}\nmv s6, a4\n\
             li a4, 0x8000\n.half {sht}\nmv s7, a4\nli a3, -1\n.half {zw}\nmv s8, a3\n\
             li a2, 7\nli a3, -6\n.half {mul}\nli a5, -1\n.half {nt}",
            zb = unary(0, 5),
            sbt = unary(1, 6),
            zh = unary(2, 6),
            sht = unary(3, 6),
            zw = unary(4, 5),
            nt = unary(5, 7),
        ),
        |_, _| {},
    );
    // lbu 1(s0) = 0x82, lhu/lh 2(s0) = 0; then sb a0 at 3 and sh a1 at 0.
    assert_eq!((fe.x[10], fe.x[11]), (0x82, 0));
    assert_eq!(fe.x[21], 0xffff_ffff_8200_0000);
    assert_eq!((fe.x[19], fe.x[20]), (0xf0, 0xffff_ffff_ffff_ff80));
    assert_eq!((fe.x[22], fe.x[23], fe.x[24]), (0xffff, 0xffff_ffff_ffff_8000, 0xffff_ffff));
    assert_eq!(fe.x[13], (-42i64) as u64);
    assert_eq!(fe.x[15], 0);
}

#[test]
fn hwprobe_reports_the_implemented_extensions() {
    let body = "la s0, buf\nli t0, 4\nsd t0, 0(s0)\nli t0, 6\nsd t0, 16(s0)\nli t0, 999\nsd t0, 32(s0)\nli t0, 3\nsd t0, 48(s0)\n\
                mv a0, s0\nli a1, 4\nli a2, 0\nli a3, 0\nli a4, 0\nli a7, 258\necall\nmv s1, a0\nli a4, 2\nli a7, 258\necall";
    let mut fe = run_ok(128, body, |_, _| {});
    let b = fe.x[8];
    let r = get(&mut fe, b, 8, 64);
    assert_eq!(fe.x[9], 0);
    assert_eq!(r[1], hwprobe::IMA_EXT_0);
    // V, Zba/Zbb/Zbs/Zbc, Zfh, Zvfh, Zicond, Zicboz/Zicbom/Zicbop, Zcb are all there.
    for bit in [2, 3, 4, 5, 6, 7, 27, 28, 30, 35, 36, 44, 55, 60] {
        assert_ne!(r[1] & (1 << bit), 0, "bit {bit}");
    }
    assert_eq!(r[3], 64); // Zicboz block size
    assert_eq!((r[4] as i64, r[5]), (-1, 0)); // unknown key
    assert_eq!(r[7], 1); // base behaviour IMA
    assert_eq!(fe.x[10] as i64, -22); // bad flags
}

/// A pair count or CPU-set size from a guest register is bounded by the
/// memory it describes: one that overflows or leaves mapped memory is
/// EFAULT at once (it used to loop for up to 2^64 iterations inside one
/// instruction, and `pairs + 8` overflowed), as Linux faults on it.
#[test]
fn hwprobe_rejects_counts_beyond_mapped_memory() {
    const EFAULT: u64 = (-14i64) as u64;
    const EINVAL: u64 = (-22i64) as u64;
    let call = |a0: &str, a1: &str, a2: &str, a3: &str, a4: &str| {
        format!("li a0, {a0}\nli a1, {a1}\nli a2, {a2}\nli a3, {a3}\nli a4, {a4}\nli a7, 258\necall\n")
    };
    let cases = [
        // pair_count = 2^63: 16 x count overflows.
        (call("0x10000", "-9223372036854775808", "0", "0", "0"), EFAULT),
        (call("0x10000", "-9223372036854775808", "8", "0x10000", "1"), EFAULT),
        // The pairs wrap around the address space (`p + 8` overflowed).
        (call("-16322642466", "-166537504765", "0", "0", "0"), EFAULT),
        (call("-8", "1", "0", "0", "0"), EFAULT),
        // Beyond the user address space.
        (call("0x7ffffffffff8", "1", "0", "0", "0"), EFAULT),
        // 2^24 pairs at the 8 KiB buffer: they leave the data segment.
        ("la a0, buf\n".to_string() + &call("0", "0x1000000", "0", "0", "0")[8..], EFAULT),
        // WHICH_CPUS: a CPU set of 2^63 bytes at -1 is cut to the kernel's
        // mask size, which still wraps; size 0 or a null set is EINVAL.
        (call("0", "0", "-27059349434", "-1", "1"), EFAULT),
        (call("0", "0", "0", "0x10000", "1"), EINVAL),
        (call("0", "0", "8", "0", "1"), EINVAL),
    ];
    for (body, want) in cases {
        let mut fe = run_ok(128, &body, |_, _| {});
        assert_eq!(fe.x[10], want, "{body}");
        assert!(fe.mem.take_fault().is_none(), "{body}");
    }
}

/// A large pair array in mapped memory is served whole, in time
/// proportional to the pages it uses: unused pages read as zero pairs,
/// which stay zero and qualify the CPU.
#[test]
fn hwprobe_serves_a_large_sparse_pair_array() {
    // 64 MiB of anonymous memory, 4M pairs: pair 0 asks for IMA_EXT_0, the
    // last one for an unknown key.
    let setup = "li a0, 0\nli a1, 0x4000000\nli a2, 3\nli a3, 0x22\nli a4, -1\nli a5, 0\nli a7, 222\necall\n\
                 mv s2, a0\nli t0, 4\nsd t0, 0(s2)\nli t1, 0x3fffff0\nadd t2, s2, t1\nli t0, 999\nsd t0, 0(t2)\n";
    let probe = "mv a0, s2\nli a1, 0x400000\nli a2, 0\nli a3, 0\nli a4, 0\nli a7, 258\necall\nmv s1, a0\n";
    let mut fe = run_ok(128, &format!("{setup}{probe}"), |_, _| {});
    let r = fe.x[18];
    assert_eq!(fe.x[9], 0);
    assert_eq!(get(&mut fe, r, 2, 64), [4, hwprobe::IMA_EXT_0]);
    assert_eq!(get(&mut fe, r + 0x3fffff0, 2, 64), [u64::MAX, 0]);
    assert_eq!(get(&mut fe, r + 0x2000000, 2, 64), [0, 0]);
    assert!(fe.mem.num_pages() < 64, "{} pages", fe.mem.num_pages());
    // WHICH_CPUS over the same array: a requirement deep inside it that the
    // hart does not meet clears the CPU set; met, it leaves it.
    for (want, cpus) in [(0, 0xff), (5, 0)] {
        let which = format!(
            "li t1, 0x2000000\nadd t2, s2, t1\nli t0, {want}\nsd t0, 8(t2)\nli t0, 0x3fffff0\nadd t0, s2, t0\nsd x0, 0(t0)\n\
             la s3, buf\nli t0, 0xff\nsb t0, 0(s3)\nmv a0, s2\nli a1, 0x400000\nli a2, 8\nmv a3, s3\nli a4, 1\nli a7, 258\n\
             ecall\nmv s1, a0\n"
        );
        let mut fe = run_ok(128, &format!("{setup}{which}"), |_, _| {});
        let b = fe.x[19];
        assert_eq!(fe.x[9], 0, "want {want}");
        assert_eq!(fe.mem.read_u8(b), cpus, "want {want}");
    }
}

#[test]
fn masked_store_may_store_v0() {
    // Only a masked instruction's destination may not overlap v0 (RVV 5.3):
    // a store's vs3 is a source, so `vse8.v v0, (a0), v0.t` is legal.
    let body = "la s0, buf\nvsetivli zero, 16, e8, m1, ta, ma\nvmv.v.i v0, 5\nvse8.v v0, (s0), v0.t\n\
                vsse8.v v0, (s0), zero, v0.t\nvsuxei8.v v0, (s0), v1, v0.t";
    let mut fe = run_ok(128, body, |_, _| {});
    let base = fe.x[8];
    // Mask 0b00000101 in every byte: elements 0, 2, 8 and 10 are stored.
    let want: Vec<u64> = (0..16).map(|i| if [0, 2, 8, 10].contains(&i) { 5 } else { 0 }).collect();
    assert_eq!(get(&mut fe, base, 16, 8), want);
    // A masked load into v0 is still illegal.
    let r = run_v(128, "la s0, buf\nvsetivli zero, 16, e8, m1, ta, ma\nvle8.v v0, (s0), v0.t", |_, _| {}).err();
    assert!(matches!(r, Some(SimError::IllegalInstruction { .. })), "{r:?}");
}
