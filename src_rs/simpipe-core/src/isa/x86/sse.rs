//! SSE scalar and packed floating point under MXCSR control: the four
//! rounding modes, flush-to-zero, denormals-are-zero and exact exception
//! flags. Values are widened exactly to the extended format, computed by
//! [`super::f80`] with a binary32/binary64 destination format (one rounding)
//! and narrowed back exactly.
//!
//! NaN results follow the SSE rules: the first source operand's NaN wins
//! (quieted), then the second's; invalid operations without a NaN operand
//! return the negative default NaN.
//!
//! In the common modes (flush-to-zero off, underflow masked) arithmetic uses
//! the exact binary32/binary64 routines shared with the RISC-V frontend,
//! which have fast round-to-nearest paths; both detect tininess after
//! rounding, as x86 does. The extended-precision path handles FTZ and
//! unmasked underflow, which need tininess of exact results too.

use super::f80::{self, Class, Cmp, Env, Fmt, F80};
use crate::isa::riscv::fpu;

const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_FZ: u32 = 1 << 15;

/// Per-instruction MXCSR state and the flags it raised.
#[derive(Clone, Copy, Debug)]
pub struct Mx {
    rc: u8,
    daz: bool,
    ftz: bool,
    ue_masked: bool,
    /// Use the extended-precision path for everything (tests).
    exact_path: bool,
    pub flags: u16,
}

impl Mx {
    pub fn new(mxcsr: u32) -> Mx {
        Mx {
            rc: ((mxcsr >> 13) & 3) as u8,
            daz: mxcsr & MXCSR_DAZ != 0,
            ftz: mxcsr & MXCSR_FZ != 0,
            ue_masked: mxcsr & (f80::UE as u32) << 7 != 0,
            exact_path: false,
            flags: 0,
        }
    }

    /// The shared binary32/binary64 routines apply.
    #[inline]
    fn fast(&self) -> bool {
        !self.ftz && self.ue_masked && !self.exact_path
    }

    /// RISC-V rounding mode for the x86 rounding control.
    #[inline]
    fn rm(&self) -> u8 {
        [0, 2, 3, 1][self.rc as usize]
    }

    /// Fold RISC-V flags into the x86 ones.
    #[inline]
    fn add_rv_flags(&mut self, f: u32) {
        let map = [
            (fpu::FLAG_NX, f80::PE),
            (fpu::FLAG_UF, f80::UE),
            (fpu::FLAG_OF, f80::OE),
            (fpu::FLAG_DZ, f80::ZE),
            (fpu::FLAG_NV, f80::IE),
        ];
        for (rv, x) in map {
            if f & rv != 0 {
                self.flags |= x;
            }
        }
    }
}

#[inline]
fn to_f64(bits: u64, dbl: bool) -> f64 {
    if dbl {
        f64::from_bits(bits)
    } else {
        f32::from_bits(bits as u32) as f64
    }
}

#[inline]
fn rv_fmt(dbl: bool) -> fpu::Fmt {
    if dbl {
        fpu::Fmt::D
    } else {
        fpu::Fmt::S
    }
}

#[inline]
fn fmt(dbl: bool) -> Fmt {
    if dbl {
        Fmt::DOUBLE
    } else {
        Fmt::SINGLE
    }
}

#[inline]
fn quiet_bit(dbl: bool) -> u64 {
    if dbl {
        1 << 51
    } else {
        1 << 22
    }
}

#[inline]
fn default_nan(dbl: bool) -> u64 {
    if dbl {
        0xfff8_0000_0000_0000
    } else {
        0xffc0_0000
    }
}

#[inline]
pub fn is_nan(bits: u64, dbl: bool) -> bool {
    if dbl {
        bits & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000
    } else {
        bits as u32 & 0x7fff_ffff > 0x7f80_0000
    }
}

#[inline]
fn is_snan(bits: u64, dbl: bool) -> bool {
    is_nan(bits, dbl) && bits & quiet_bit(dbl) == 0
}

#[inline]
fn is_denormal(bits: u64, dbl: bool) -> bool {
    if dbl {
        bits & 0x7ff0_0000_0000_0000 == 0 && bits << 1 != 0
    } else {
        bits as u32 & 0x7f80_0000 == 0 && (bits as u32) << 1 != 0
    }
}

/// Source operand after DAZ (denormals read as signed zeros).
#[inline]
fn daz(bits: u64, dbl: bool, mx: &Mx) -> u64 {
    if mx.daz && is_denormal(bits, dbl) {
        bits & if dbl { 1 << 63 } else { 1 << 31 }
    } else {
        bits
    }
}

/// Exact widening of a non-NaN operand (DE for denormals).
fn widen(bits: u64, dbl: bool, mx: &mut Mx) -> F80 {
    let bits = daz(bits, dbl, mx);
    let mut env = Env::new(0, 64);
    let x = if dbl { f80::from_f64(bits, &mut env) } else { f80::from_f32(bits as u32, &mut env) };
    mx.flags |= env.flags;
    x
}

/// Exact narrowing of a value already representable in the format.
fn narrow(x: F80, dbl: bool) -> u64 {
    let mut env = Env::new(0, 64);
    if dbl {
        f80::to_f64(x, &mut env)
    } else {
        f80::to_f32(x, &mut env) as u64
    }
}

/// Commit a rounded result: flags, FTZ, and underflow on any tiny result
/// when underflow is unmasked.
fn result(r: F80, env: &Env, dbl: bool, mx: &mut Mx) -> u64 {
    if r.is_nan() {
        mx.flags |= env.flags;
        return default_nan(dbl);
    }
    let mut flags = env.flags;
    if env.tiny && !mx.ue_masked {
        flags |= f80::UE;
    }
    if env.tiny && mx.ue_masked && mx.ftz {
        mx.flags |= flags | f80::UE | f80::PE;
        return narrow(F80::zero(r.sign()), dbl);
    }
    mx.flags |= flags;
    narrow(r, dbl)
}

/// NaN result of a two-operand operation (`x` the first source).
fn nan_result(x: u64, y: u64, xn: bool, yn: bool, dbl: bool) -> u64 {
    if xn {
        x | quiet_bit(dbl)
    } else if yn {
        y | quiet_bit(dbl)
    } else {
        default_nan(dbl)
    }
}

/// Arithmetic: op 0 add, 1 mul, 2 sub, 3 div, 4 sqrt (of `y`), 5 min, 6 max.
pub fn arith(op: u8, x: u64, y: u64, dbl: bool, mx: &mut Mx) -> u64 {
    let xn = op != 4 && is_nan(x, dbl);
    let yn = is_nan(y, dbl);
    if op >= 5 {
        // min/max: any NaN raises invalid and returns the second operand,
        // as do equal operands (including zeros of either sign).
        if xn || yn {
            mx.flags |= f80::IE;
            return y;
        }
        let (xd, yd) = (daz(x, dbl, mx), daz(y, dbl, mx));
        let a = widen(x, dbl, mx);
        let b = widen(y, dbl, mx);
        let mut env = Env::new(0, 64);
        let c = f80::compare(a, b, false, &mut env);
        let first = if op == 5 { c == Cmp::Less } else { c == Cmp::Greater };
        return if first { xd } else { yd };
    }
    if xn || yn {
        if (xn && is_snan(x, dbl)) || (yn && is_snan(y, dbl)) {
            mx.flags |= f80::IE;
        }
        return nan_result(x, y, xn, yn, dbl);
    }
    if op == 4 {
        // The square root of a negative non-zero value (a denormal included)
        // is invalid; the invalid operation takes precedence over the
        // denormal-operand exception, as in the x87 `fsqrt`.
        let sign = if dbl { 1 << 63 } else { 1 << 31 };
        let yd = daz(y, dbl, mx);
        if yd & sign != 0 && yd & (sign - 1) != 0 {
            mx.flags |= f80::IE;
            return default_nan(dbl);
        }
    }
    if mx.fast() {
        let (xd, yd) = (daz(x, dbl, mx), daz(y, dbl, mx));
        if (op != 4 && is_denormal(xd, dbl)) || is_denormal(yd, dbl) {
            mx.flags |= f80::DE;
        }
        let (a, b) = (to_f64(xd, dbl), to_f64(yd, dbl));
        let (fm, rm) = (rv_fmt(dbl), mx.rm());
        let (r, f) = match op {
            0 => fpu::add(a, b, false, fm, rm),
            1 => fpu::mul(a, b, false, fm, rm),
            2 => fpu::add(a, -b, false, fm, rm),
            3 => fpu::div(a, b, false, fm, rm),
            _ => fpu::sqrt(b, false, fm, rm),
        };
        mx.add_rv_flags(f);
        return if f & fpu::FLAG_NV != 0 { default_nan(dbl) } else { r };
    }
    let b = widen(y, dbl, mx);
    let mut env = Env::with_fmt(mx.rc, fmt(dbl));
    let r = match op {
        4 => f80::sqrt(b, &mut env),
        _ => {
            let a = widen(x, dbl, mx);
            match op {
                0 => f80::add(a, b, false, &mut env),
                1 => f80::mul(a, b, &mut env),
                2 => f80::add(a, b, true, &mut env),
                _ => f80::div(a, b, &mut env),
            }
        }
    };
    result(r, &env, dbl, mx)
}

/// Compare (`ucomis`/`comis` and `cmpps` predicates). Invalid is raised by
/// signaling NaNs, and by quiet NaNs when `signal`.
pub fn compare(x: u64, y: u64, dbl: bool, signal: bool, mx: &mut Mx) -> Cmp {
    let (xn, yn) = (is_nan(x, dbl), is_nan(y, dbl));
    if xn || yn {
        if signal || is_snan(x, dbl) || is_snan(y, dbl) {
            mx.flags |= f80::IE;
        }
        return Cmp::Unordered;
    }
    let (xd, yd) = (daz(x, dbl, mx), daz(y, dbl, mx));
    if is_denormal(xd, dbl) || is_denormal(yd, dbl) {
        mx.flags |= f80::DE;
    }
    let (a, b) = (to_f64(xd, dbl), to_f64(yd, dbl));
    if a < b {
        Cmp::Less
    } else if a > b {
        Cmp::Greater
    } else {
        Cmp::Equal
    }
}

/// Signed integer to floating point with the MXCSR rounding mode.
pub fn from_int(v: i64, dbl: bool, mx: &mut Mx) -> u64 {
    if !mx.exact_path {
        // Small integers convert exactly.
        let exact_bits = if dbl { 53 } else { 24 };
        if v.unsigned_abs() >> exact_bits == 0 {
            return if dbl { (v as f64).to_bits() } else { (v as f32).to_bits() as u64 };
        }
        let (r, f) = fpu::from_int(v as i128, rv_fmt(dbl), mx.rm());
        mx.add_rv_flags(f);
        return r;
    }
    let mut env = Env::with_fmt(mx.rc, fmt(dbl));
    let r = f80::round_value(f80::from_int(v), fmt(dbl), &mut env);
    mx.flags |= env.flags;
    narrow(r, dbl)
}

/// Floating point to a signed integer of `bits` bits, rounding with MXCSR
/// or truncating. Invalid conversions return the integer indefinite.
pub fn to_int(x: u64, dbl: bool, trunc: bool, bits: u32, mx: &mut Mx) -> u64 {
    let indefinite = 1u64 << (bits - 1);
    if is_nan(x, dbl) {
        mx.flags |= f80::IE;
        return indefinite;
    }
    if !mx.exact_path {
        // Exact on the host: every binary32/binary64 value is an f64, and so
        // is its rounded integer value.
        let v = to_f64(daz(x, dbl, mx), dbl);
        let r = match if trunc { 3 } else { mx.rc } {
            0 => v.round_ties_even(),
            1 => v.floor(),
            2 => v.ceil(),
            _ => v.trunc(),
        };
        let lim = if bits == 64 { 9_223_372_036_854_775_808.0 } else { 2_147_483_648.0 };
        if !(r >= -lim && r < lim) {
            mx.flags |= f80::IE;
            return indefinite;
        }
        if r != v {
            mx.flags |= f80::PE;
        }
        return if bits == 64 { r as i64 as u64 } else { r as i64 as u32 as u64 };
    }
    let mut env = Env::new(0, 64);
    let a = {
        let x = daz(x, dbl, mx);
        if dbl {
            f80::from_f64(x, &mut env)
        } else {
            f80::from_f32(x as u32, &mut env)
        }
    };
    let mut env = Env::new(0, 64);
    let r = f80::to_int(a, bits, if trunc { 3 } else { mx.rc }, &mut env);
    mx.flags |= env.flags;
    match r {
        Some(v) if bits == 64 => v as u64,
        Some(v) => v as u32 as u64,
        None => indefinite,
    }
}

/// Convert between binary32 and binary64 (`to_dbl`: widen).
pub fn convert(x: u64, to_dbl: bool, mx: &mut Mx) -> u64 {
    let from_dbl = !to_dbl;
    if is_nan(x, from_dbl) {
        if is_snan(x, from_dbl) {
            mx.flags |= f80::IE;
        }
        return if to_dbl {
            let sign = (x >> 31 & 1) << 63;
            sign | 0x7ff8_0000_0000_0000 | ((x & 0x7f_ffff) << 29)
        } else {
            let sign = (x >> 63 & 1) << 31;
            sign | 0x7fc0_0000 | ((x >> 29) & 0x3f_ffff)
        };
    }
    let a = widen(x, from_dbl, mx);
    if to_dbl {
        return narrow(a, true);
    }
    match a.class() {
        Class::Zero | Class::Inf => narrow(a, false),
        _ if mx.fast() => {
            let (r, f) = fpu::narrow(f64::from_bits(daz(x, true, mx)), false, mx.rm());
            mx.add_rv_flags(f);
            r
        }
        _ => {
            let mut env = Env::with_fmt(mx.rc, Fmt::SINGLE);
            let r = f80::round_value(a, Fmt::SINGLE, &mut env);
            result(r, &env, false, mx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mx(rc: u32) -> Mx {
        Mx::new(0x1f80 | (rc << 13))
    }

    #[test]
    fn directed_rounding_and_flags() {
        let (one, three) = (1.0f64.to_bits(), 3.0f64.to_bits());
        let mut m = mx(0);
        assert_eq!(f64::from_bits(arith(3, one, three, true, &mut m)), 1.0 / 3.0);
        assert_eq!(m.flags, f80::PE);
        let mut up = mx(2);
        let mut down = mx(1);
        let u = f64::from_bits(arith(3, one, three, true, &mut up));
        let d = f64::from_bits(arith(3, one, three, true, &mut down));
        assert!(u > d);
        assert_eq!(u.to_bits() - d.to_bits(), 1);
        // Overflow in single precision.
        let mut m = mx(0);
        let big = 1e30f32.to_bits() as u64;
        assert_eq!(arith(1, big, big, false, &mut m), f32::INFINITY.to_bits() as u64);
        assert_eq!(m.flags, f80::OE | f80::PE);
        // Exact results raise nothing.
        let mut m = mx(0);
        assert_eq!(f64::from_bits(arith(0, one, three, true, &mut m)), 4.0);
        assert_eq!(m.flags, 0);
    }

    #[test]
    fn nan_rules_and_invalid() {
        let snan = 0x7ff0_0000_0000_0001u64;
        let qnan = 0x7ff8_0000_0000_0002u64;
        let mut m = mx(0);
        assert_eq!(arith(0, snan, qnan, true, &mut m), snan | 1 << 51);
        assert_eq!(m.flags, f80::IE);
        let mut m = mx(0);
        assert_eq!(arith(0, 1.0f64.to_bits(), qnan, true, &mut m), qnan);
        assert_eq!(m.flags, 0);
        let mut m = mx(0);
        assert_eq!(arith(4, 0, (-1.0f64).to_bits(), true, &mut m), 0xfff8_0000_0000_0000);
        assert_eq!(m.flags, f80::IE);
        // minsd with a quiet NaN signals and returns the second operand.
        let mut m = mx(0);
        assert_eq!(arith(5, qnan, 2.0f64.to_bits(), true, &mut m), 2.0f64.to_bits());
        assert_eq!(m.flags, f80::IE);
    }

    #[test]
    fn square_root_of_a_negative_denormal_is_only_invalid() {
        // Invalid takes precedence over the denormal operand (as in fsqrt).
        for (y, dbl) in [(0x8000_0000_0000_0001u64, true), (0x8000_0001, false), (0x800f_ffff_ffff_ffff, true)] {
            for exact_path in [false, true] {
                let mut m = mx(0);
                m.exact_path = exact_path;
                assert_eq!(arith(4, 0, y, dbl, &mut m), default_nan(dbl), "{y:#x}");
                assert_eq!(m.flags, f80::IE, "{y:#x} exact path {exact_path}");
            }
        }
        let mut e = Env::new(0, 64);
        let x87 = f80::sqrt(f80::from_f64(0x8000_0000_0000_0001, &mut Env::new(0, 64)), &mut e);
        assert_eq!((x87, e.flags), (F80::INDEFINITE, f80::IE));
        // A positive denormal still signals denormal; -0 is its own root.
        let mut m = mx(0);
        arith(4, 0, 2, true, &mut m);
        assert_eq!(m.flags, f80::DE | f80::PE);
        let mut m = mx(0);
        assert_eq!(arith(4, 0, 1 << 63, true, &mut m), 1 << 63);
        assert_eq!(m.flags, 0);
    }

    #[test]
    fn conversions() {
        let mut m = mx(0);
        assert_eq!(to_int(2.5f64.to_bits(), true, false, 32, &mut m), 2);
        assert_eq!(m.flags, f80::PE);
        let mut m = mx(2);
        assert_eq!(to_int(2.1f64.to_bits(), true, false, 32, &mut m), 3);
        assert_eq!(to_int(2.9f64.to_bits(), true, true, 32, &mut m), 2);
        let mut m = mx(0);
        assert_eq!(to_int(3e9f64.to_bits(), true, true, 32, &mut m), 0x8000_0000);
        assert_eq!(m.flags, f80::IE);
        let mut m = mx(1);
        let v = (1u64 << 53) + 1;
        assert_eq!(from_int(v as i64, true, &mut m), ((1u64 << 53) as f64).to_bits());
        assert_eq!(m.flags, f80::PE);
        let mut m = mx(0);
        assert_eq!(convert(0.1f64.to_bits(), false, &mut m), 0.1f32.to_bits() as u64);
        assert_eq!(m.flags, f80::PE);
        // Tiny result: underflow with FTZ off, flushed to zero with FTZ on.
        let tiny = 1e-40f64.to_bits();
        let mut m = mx(0);
        assert_eq!(convert(tiny, false, &mut m), 1e-40f32.to_bits() as u64);
        assert_eq!(m.flags, f80::UE | f80::PE);
        let mut m = Mx::new(0x1f80 | MXCSR_FZ);
        assert_eq!(convert(tiny, false, &mut m), 0);
        assert_eq!(m.flags, f80::UE | f80::PE);
    }

    /// The fast path (shared binary32/binary64 routines and host conversions)
    /// and the extended-precision path agree bit for bit, flags included.
    #[test]
    fn fast_and_extended_paths_agree() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let pick = |dbl: bool, r: u64, r2: u64| -> u64 {
            let sign = r >> 63;
            if dbl {
                let e = match r % 7 {
                    0 => 0,
                    1 => 1 + r % 4,
                    2 => 2046 - r % 4,
                    3 => 0x7ff,
                    _ => 1023 - 60 + (r >> 8) % 120,
                };
                let frac = r2 & ((1 << 52) - 1);
                let frac = if r.is_multiple_of(11) { frac & !((1 << 40) - 1) } else { frac };
                sign << 63 | e << 52 | frac
            } else {
                let e = match r % 7 {
                    0 => 0,
                    1 => 1 + r % 4,
                    2 => 254 - r % 4,
                    3 => 0xff,
                    _ => 127 - 30 + (r >> 8) % 60,
                };
                let frac = r2 & ((1 << 23) - 1);
                sign << 31 | e << 23 | frac
            }
        };
        for n in 0..200_000u64 {
            let dbl = n & 1 == 0;
            let (x, y) = (pick(dbl, next(), next()), pick(dbl, next(), next()));
            let mxcsr = (0x1f80 | ((n >> 1) % 4) << 13) as u32;
            let mut fast = Mx::new(mxcsr);
            let mut slow = Mx::new(mxcsr);
            slow.exact_path = true;
            let op = ((n >> 3) % 7) as u8;
            let (a, b) = (arith(op, x, y, dbl, &mut fast), arith(op, x, y, dbl, &mut slow));
            assert_eq!((a, fast.flags), (b, slow.flags), "op {op} {x:#x} {y:#x} dbl {dbl} mxcsr {mxcsr:#x}");
            let v = next() as i64 >> (next() % 64);
            assert_eq!(from_int(v, dbl, &mut fast), from_int(v, dbl, &mut slow), "{v}");
            for (bits, trunc) in [(32, false), (64, true), (64, false)] {
                assert_eq!(to_int(x, dbl, trunc, bits, &mut fast), to_int(x, dbl, trunc, bits, &mut slow), "{x:#x}");
            }
            if dbl {
                assert_eq!(convert(x, false, &mut fast), convert(x, false, &mut slow), "{x:#x}");
            }
            assert_eq!(fast.flags, slow.flags, "conversions of {x:#x} {v}");
        }
    }
}
