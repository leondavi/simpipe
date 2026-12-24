//! IEEE 754 binary16/binary32/binary64 arithmetic with the five RISC-V
//! rounding modes and exact exception flags, built on host f64 arithmetic.
//!
//! Each operation first handles NaN, infinity and zero operands, then forms
//! the exact result as `(hi + tail) * 2^k`: `hi` is the round-to-nearest f64
//! result computed in a normalized range and `tail` the exact (error-free
//! transform) residual. [`round_exact`] rounds that value to the destination
//! format with any rounding mode, detecting inexact, overflow and underflow
//! (tininess after rounding, as RISC-V specifies). Half- and
//! single-precision operands are widened to f64 exactly, so the same code
//! serves every format without double-rounding errors.

pub const CNAN16: u16 = 0x7e00;
pub const CNAN32: u32 = 0x7fc0_0000;
pub const CNAN64: u64 = 0x7ff8_0000_0000_0000;
pub const FLAG_NX: u32 = 1;
pub const FLAG_UF: u32 = 2;
pub const FLAG_OF: u32 = 4;
pub const FLAG_DZ: u32 = 8;
pub const FLAG_NV: u32 = 16;

/// Destination format of a rounded FP result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmt {
    S,
    D,
    /// binary16 (Zfh); result bits are the low 16 bits.
    H,
}

/// Exact binary16 value of `bits` as an f64.
pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((bits >> 10) & 0x1f) as i32;
    let m = (bits & 0x3ff) as f64;
    match e {
        0 => sign * m * pow2(-24),
        31 if m == 0.0 => sign * f64::INFINITY,
        31 => {
            // Keep the payload's quiet bit so callers can tell sNaN from qNaN.
            let q = if bits & 0x200 != 0 { 0x0008_0000_0000_0000 } else { 0x0004_0000_0000_0000 };
            f64::from_bits(0x7ff0_0000_0000_0000 | q | ((bits & 0x8000) as u64) << 48)
        }
        _ => sign * (1024.0 + m) * pow2(e - 25),
    }
}

/// binary16 bits of an f64 that is exactly representable in binary16 (or
/// infinite; NaN gives the canonical NaN).
fn f64_to_f16_exact(v: f64) -> u64 {
    if v.is_nan() {
        return CNAN16 as u64;
    }
    let sign = if v.is_sign_negative() { 0x8000u64 } else { 0 };
    let a = v.abs();
    if a.is_infinite() {
        return sign | 0x7c00;
    }
    if a == 0.0 {
        return sign;
    }
    if a < pow2(-14) {
        // Subnormal: an integer multiple of 2^-24.
        return sign | (a * pow2(24)) as u64;
    }
    let (m, e) = split(a);
    sign | (((e + 15) as u64) << 10) | ((m - 1.0) * 1024.0) as u64
}

/// 2^e as an f64 (0 below the subnormal range, inf above the normal range).
#[inline]
fn pow2(e: i32) -> f64 {
    if e >= -1022 {
        if e > 1023 {
            f64::INFINITY
        } else {
            f64::from_bits(((e + 1023) as u64) << 52)
        }
    } else if e >= -1074 {
        f64::from_bits(1u64 << (e + 1074))
    } else {
        0.0
    }
}

/// `m * 2^e` for an integer `m < 2^55` whose scaled value is representable.
#[inline]
fn ldexp_exact(m: f64, e: i32) -> f64 {
    if e >= -1022 {
        m * pow2(e)
    } else {
        m * pow2(e + 1022) * pow2(-1022)
    }
}

/// Split a finite non-zero `x` into `m * 2^e` with `|m|` in [1, 2); `m` keeps the sign of `x`.
#[inline]
fn split(x: f64) -> (f64, i32) {
    let (x, adj) = if x.to_bits() & 0x7ff0_0000_0000_0000 == 0 { (x * pow2(64), 64) } else { (x, 0) };
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i32 - 1023 - adj;
    (f64::from_bits((b & 0x800f_ffff_ffff_ffff) | (1023 << 52)), e)
}

/// Error-free sum: `s + e == a + b` exactly (barring overflow).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Add `b` to a non-overlapping expansion ordered by increasing magnitude
/// (Shewchuk's grow-expansion). The result is exact, non-overlapping and
/// ordered the same way.
#[inline]
fn grow<const N: usize, const M: usize>(e: &[f64; N], b: f64) -> [f64; M] {
    debug_assert_eq!(M, N + 1);
    let mut out = [0.0; M];
    let mut q = b;
    for (o, &x) in out.iter_mut().zip(e.iter()) {
        let (s, err) = two_sum(q, x);
        *o = err;
        q = s;
    }
    out[N] = q;
    out
}

/// Sign of the sum of a non-overlapping expansion: the sign of its largest non-zero term.
#[inline]
fn exp_sign(e: &[f64]) -> i32 {
    for &v in e.iter().rev() {
        if v != 0.0 {
            return if v > 0.0 { 1 } else { -1 };
        }
    }
    0
}

/// An exact real value `(hi + sum(tail)) * 2^k`. `hi` is finite, non-zero
/// and at most half an ulp away from the scaled value; `tail` is a
/// non-overlapping expansion in increasing magnitude. With `no_tie` the value
/// is known never to lie exactly halfway between two f64 values (quotients
/// and square roots), and the tail may then be an approximation with the
/// correct sign.
#[derive(Clone, Copy, Debug)]
struct Exact {
    hi: f64,
    tail: [f64; 4],
    k: i32,
    no_tie: bool,
}

impl Exact {
    fn new(hi: f64, lo: f64, k: i32) -> Self {
        Exact { hi, tail: [0.0, 0.0, 0.0, lo], k, no_tie: false }
    }
}

/// Round an exact value to `fmt` with rounding mode `rm` (0..=4). Returns the
/// result bits (f32 bits for `Fmt::S`) and the NX/UF/OF flags.
fn round_exact(x: Exact, fmt: Fmt, rm: u8) -> (u64, u32) {
    let (p, emin, emax) = match fmt {
        Fmt::S => (24, -126, 127),
        Fmt::D => (53, -1022, 1023),
        Fmt::H => (11, -14, 15),
    };
    let neg = x.hi < 0.0;
    let (hi, tail) = if neg { (-x.hi, x.tail.map(|t| -t)) } else { (x.hi, x.tail) };
    let ts = exp_sign(&tail);
    let (hm, he_raw) = split(hi);
    let he = he_raw + x.k; // exponent of hi in the true domain
    let ev = he - (hm == 1.0 && ts < 0) as i32; // exponent of the exact value

    // Round to an integer multiple of 2^qe; returns (multiple, inexact).
    let round_at = |qe: i32| -> (u64, bool) {
        let s = he - qe;
        let (lo_int, cmp, inexact) = if s < -1 {
            // Less than a quarter of the quantum.
            (0u64, -1, true)
        } else {
            let xq = hm * pow2(s);
            let fl = xq.floor();
            let f0 = xq - fl;
            if f0 == 0.0 {
                // Half the quantum, in hi's own scale.
                let half = pow2(he_raw - s - 1);
                match ts {
                    0 => (fl as u64, 0, false),
                    // Just below the integer `fl`: the fraction is 1 + tail/quantum.
                    -1 => {
                        let c = if x.no_tie { 1 } else { exp_sign(&grow::<4, 5>(&tail, half)) };
                        (fl as u64 - 1, c, true)
                    }
                    _ => {
                        let c = if x.no_tie { -1 } else { exp_sign(&grow::<4, 5>(&tail, -half)) };
                        (fl as u64, c, true)
                    }
                }
            } else {
                // The tail is smaller than the distance from f0 to 1/2 unless f0 == 1/2.
                let d = f0 - 0.5;
                (
                    fl as u64,
                    if d > 0.0 {
                        1
                    } else if d < 0.0 {
                        -1
                    } else {
                        ts
                    },
                    true,
                )
            }
        };
        let up = inexact
            && match rm {
                0 => cmp > 0 || (cmp == 0 && lo_int & 1 == 1),
                1 => false,
                2 => neg,
                3 => !neg,
                _ => cmp >= 0,
            };
        (lo_int + up as u64, inexact)
    };
    let qe = ev.max(emin) - (p - 1);
    let (m, inexact) = round_at(qe);
    let sign = if neg { -1.0 } else { 1.0 };
    let to_bits = |v: f64| match fmt {
        Fmt::S => (v as f32).to_bits() as u64,
        Fmt::D => v.to_bits(),
        Fmt::H => f64_to_f16_exact(v),
    };
    if m != 0 && (63 - m.leading_zeros() as i32) + qe > emax {
        let to_max = match rm {
            1 => true,
            2 => !neg,
            3 => neg,
            _ => false,
        };
        let v = if to_max { pow2(emax) * (2.0 - pow2(1 - p)) } else { f64::INFINITY };
        return (to_bits(sign * v), FLAG_OF | FLAG_NX);
    }
    let mut flags = 0;
    if inexact {
        flags |= FLAG_NX;
        // Tiny after rounding: the result rounded with an unbounded exponent is below 2^emin.
        if ev < emin && !(ev == emin - 1 && round_at(ev - (p - 1)).0 == 1u64 << p) {
            flags |= FLAG_UF;
        }
    }
    (to_bits(sign * ldexp_exact(m as f64, qe)), flags)
}

/// Round-to-nearest-even fast path for single precision: `r` is the host
/// f32 result and `exact_hi + (lo_nonzero ? residual : 0)` the exact value.
/// Declines (None) near overflow/underflow, where the flags need care.
#[inline]
fn fast_s(r: f32, exact_hi: f64, lo_nonzero: bool) -> Option<(u64, u32)> {
    if r.is_finite() && r.abs() > f32::MIN_POSITIVE {
        Some((r.to_bits() as u64, if lo_nonzero || r as f64 != exact_hi { FLAG_NX } else { 0 }))
    } else {
        None
    }
}

/// Lower bound of the range where error-free transforms of f64 operations
/// are exact (no underflow in the residuals).
const SAFE_LO: f64 = 1.0e-270; // about 2^-897
/// Upper bound keeping intermediate products and sums finite.
const SAFE_HI: f64 = 1.0e270;

#[inline]
fn safe(x: f64) -> bool {
    let a = x.abs();
    (SAFE_LO..=SAFE_HI).contains(&a)
}

/// Bits of an exactly representable value in `fmt` (NaN becomes the canonical NaN).
#[inline]
fn pack(fmt: Fmt, v: f64) -> u64 {
    match fmt {
        Fmt::S if v.is_nan() => CNAN32 as u64,
        Fmt::S => (v as f32).to_bits() as u64,
        Fmt::D if v.is_nan() => CNAN64,
        Fmt::D => v.to_bits(),
        Fmt::H => f64_to_f16_exact(v),
    }
}

/// Zero produced by an exact cancellation (x + -x): -0 only when rounding down.
#[inline]
fn cancel_zero(rm: u8) -> f64 {
    if rm == 2 {
        -0.0
    } else {
        0.0
    }
}

/// Sum of two zeros: zeros of the same sign keep it, otherwise as [`cancel_zero`].
#[inline]
fn zero_sum(a_neg: bool, b_neg: bool, rm: u8) -> f64 {
    match (a_neg, b_neg) {
        (true, true) => -0.0,
        (false, false) => 0.0,
        _ => cancel_zero(rm),
    }
}

// The operations take their operands as f64 values (single-precision operands
// widened exactly) and return (result bits in `fmt`, flags). `snan` tells
// whether any original operand is a signaling NaN, which widening would hide.

pub fn add(a: f64, b: f64, snan: bool, fmt: Fmt, rm: u8) -> (u64, u32) {
    if a.is_nan() || b.is_nan() {
        return (pack(fmt, f64::NAN), if snan { FLAG_NV } else { 0 });
    }
    if a.is_infinite() || b.is_infinite() {
        if a.is_infinite() && b.is_infinite() && a.is_sign_negative() != b.is_sign_negative() {
            return (pack(fmt, f64::NAN), FLAG_NV);
        }
        return (pack(fmt, if a.is_infinite() { a } else { b }), 0);
    }
    if a == 0.0 && b == 0.0 {
        return (pack(fmt, zero_sum(a.is_sign_negative(), b.is_sign_negative(), rm)), 0);
    }
    if a == 0.0 || b == 0.0 {
        return (pack(fmt, if a == 0.0 { b } else { a }), 0);
    }
    let (mut s, mut e) = two_sum(a, b);
    if fmt == Fmt::S && rm == 0 {
        if let Some(r) = fast_s(a as f32 + b as f32, s, e != 0.0) {
            return r;
        }
    }
    if fmt == Fmt::D && rm == 0 && s.is_finite() {
        // Fast path: the host result is the round-to-nearest-even result and
        // sums never underflow inexactly.
        return (s.to_bits(), if e != 0.0 { FLAG_NX } else { 0 });
    }
    let mut k = 0;
    // Near the top of the range the sum or the intermediate `s - a` of
    // two_sum can overflow (the residual is then NaN): rescale instead.
    if !s.is_finite() || !e.is_finite() {
        (s, e) = two_sum(a * 0.25, b * 0.25);
        k = 2;
    }
    if s == 0.0 {
        return (pack(fmt, cancel_zero(rm)), 0);
    }
    round_exact(Exact::new(s, e, k), fmt, rm)
}

pub fn mul(a: f64, b: f64, snan: bool, fmt: Fmt, rm: u8) -> (u64, u32) {
    if a.is_nan() || b.is_nan() {
        return (pack(fmt, f64::NAN), if snan { FLAG_NV } else { 0 });
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    if a.is_infinite() || b.is_infinite() {
        if a == 0.0 || b == 0.0 {
            return (pack(fmt, f64::NAN), FLAG_NV);
        }
        return (pack(fmt, if neg { f64::NEG_INFINITY } else { f64::INFINITY }), 0);
    }
    if a == 0.0 || b == 0.0 {
        return (pack(fmt, if neg { -0.0 } else { 0.0 }), 0);
    }
    if fmt == Fmt::S && rm == 0 {
        // Single-precision products are exact in f64.
        if let Some(r) = fast_s(a as f32 * b as f32, a * b, false) {
            return r;
        }
    }
    if fmt == Fmt::D && rm == 0 {
        let p = a * b;
        // At or above 2^-969 the product error is exactly representable.
        if p.is_finite() && p.abs() >= pow2(-969) {
            return (p.to_bits(), if a.mul_add(b, -p) != 0.0 { FLAG_NX } else { 0 });
        }
    }
    let (ma, ea) = split(a);
    let (mb, eb) = split(b);
    let h = ma * mb;
    round_exact(Exact::new(h, ma.mul_add(mb, -h), ea + eb), fmt, rm)
}

pub fn div(a: f64, b: f64, snan: bool, fmt: Fmt, rm: u8) -> (u64, u32) {
    if a.is_nan() || b.is_nan() {
        return (pack(fmt, f64::NAN), if snan { FLAG_NV } else { 0 });
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let inf = if neg { f64::NEG_INFINITY } else { f64::INFINITY };
    let zero = if neg { -0.0 } else { 0.0 };
    if a.is_infinite() {
        return if b.is_infinite() { (pack(fmt, f64::NAN), FLAG_NV) } else { (pack(fmt, inf), 0) };
    }
    if b.is_infinite() {
        return (pack(fmt, zero), 0);
    }
    if b == 0.0 {
        return if a == 0.0 { (pack(fmt, f64::NAN), FLAG_NV) } else { (pack(fmt, inf), FLAG_DZ) };
    }
    if a == 0.0 {
        return (pack(fmt, zero), 0);
    }
    if rm == 0 {
        match fmt {
            Fmt::S => {
                let q = a / b;
                if let Some(r) = fast_s(a as f32 / b as f32, q, (-q).mul_add(b, a) != 0.0) {
                    return r;
                }
            }
            Fmt::D => {
                let q = a / b;
                if safe(a) && safe(b) && safe(q) {
                    return (q.to_bits(), if (-q).mul_add(b, a) != 0.0 { FLAG_NX } else { 0 });
                }
            }
            Fmt::H => {}
        }
    }
    let (ma, ea) = split(a);
    let (mb, eb) = split(b);
    let q = ma / mb;
    let r = (-q).mul_add(mb, ma); // exact remainder
    round_exact(Exact { hi: q, tail: [0.0, 0.0, 0.0, r / mb], k: ea - eb, no_tie: true }, fmt, rm)
}

pub fn sqrt(a: f64, snan: bool, fmt: Fmt, rm: u8) -> (u64, u32) {
    if a.is_nan() {
        return (pack(fmt, f64::NAN), if snan { FLAG_NV } else { 0 });
    }
    if a == 0.0 || a == f64::INFINITY {
        return (pack(fmt, a), 0);
    }
    if a < 0.0 {
        return (pack(fmt, f64::NAN), FLAG_NV);
    }
    if rm == 0 {
        let r = a.sqrt();
        match fmt {
            Fmt::S => {
                if let Some(x) = fast_s((a as f32).sqrt(), r, (-r).mul_add(r, a) != 0.0) {
                    return x;
                }
            }
            Fmt::D if safe(a) => return (r.to_bits(), if (-r).mul_add(r, a) != 0.0 { FLAG_NX } else { 0 }),
            Fmt::D | Fmt::H => {}
        }
    }
    let (mut m, mut e) = split(a);
    if e & 1 != 0 {
        m *= 2.0;
        e -= 1;
    }
    let s = m.sqrt();
    let r = (-s).mul_add(s, m); // exact: m - s*s
    round_exact(Exact { hi: s, tail: [0.0, 0.0, 0.0, r / (2.0 * s)], k: e / 2, no_tie: true }, fmt, rm)
}

/// Fused `a * b + c` with a single rounding.
pub fn fma(a: f64, b: f64, c: f64, snan: bool, fmt: Fmt, rm: u8) -> (u64, u32) {
    let inf_zero = (a.is_infinite() && b == 0.0) || (b.is_infinite() && a == 0.0);
    if a.is_nan() || b.is_nan() || c.is_nan() {
        // inf * 0 raises NV even when the addend is a quiet NaN.
        return (pack(fmt, f64::NAN), if snan || inf_zero { FLAG_NV } else { 0 });
    }
    if inf_zero {
        return (pack(fmt, f64::NAN), FLAG_NV);
    }
    let pneg = a.is_sign_negative() != b.is_sign_negative();
    if a.is_infinite() || b.is_infinite() {
        if c.is_infinite() && c.is_sign_negative() != pneg {
            return (pack(fmt, f64::NAN), FLAG_NV);
        }
        return (pack(fmt, if pneg { f64::NEG_INFINITY } else { f64::INFINITY }), 0);
    }
    if c.is_infinite() {
        return (pack(fmt, c), 0);
    }
    if a == 0.0 || b == 0.0 {
        if c == 0.0 {
            return (pack(fmt, zero_sum(pneg, c.is_sign_negative(), rm)), 0);
        }
        return (pack(fmt, c), 0);
    }
    if c == 0.0 {
        return mul(a, b, false, fmt, rm);
    }
    let x = match fmt {
        Fmt::S | Fmt::H => {
            // Half- and single-precision products are exact in f64.
            let (s, e) = two_sum(a * b, c);
            if s == 0.0 {
                return (pack(fmt, cancel_zero(rm)), 0);
            }
            if rm == 0 && fmt == Fmt::S {
                if let Some(r) = fast_s((a as f32).mul_add(b as f32, c as f32), s, e != 0.0) {
                    return r;
                }
            }
            Exact::new(s, e, 0)
        }
        Fmt::D => {
            if rm == 0 && safe(a) && safe(b) && safe(c) {
                let h = a * b;
                let r1 = a.mul_add(b, c);
                if safe(h) && r1.is_finite() && r1.abs() >= SAFE_LO {
                    let l = a.mul_add(b, -h);
                    let e3: [f64; 3] = grow(&[l, h], c);
                    let t: [f64; 4] = grow(&e3, -r1);
                    return (r1.to_bits(), if exp_sign(&t) != 0 { FLAG_NX } else { 0 });
                }
            }
            let (ma, ea) = split(a);
            let (mb, eb) = split(b);
            let (mc, ec) = split(c);
            let kp = ea + eb;
            let d = ec - kp;
            // A term more than 2^200 times smaller than the other only acts as a
            // sticky bit; it is replaced by a tiny value of the same sign.
            let sticky = pow2(-1000);
            if d > 200 {
                Exact { hi: mc, tail: [0.0, 0.0, 0.0, if pneg { -sticky } else { sticky }], k: ec, no_tie: false }
            } else {
                let h = ma * mb;
                let l = ma.mul_add(mb, -h);
                if d < -200 {
                    let cs = if c < 0.0 { -sticky } else { sticky };
                    Exact { hi: h, tail: [0.0, 0.0, cs, l], k: kp, no_tie: false }
                } else {
                    let cc = mc * pow2(d);
                    let r1 = ma.mul_add(mb, cc);
                    if r1 == 0.0 {
                        return (pack(fmt, cancel_zero(rm)), 0);
                    }
                    // Exact residual (h + l + cc) - r1 as a non-overlapping expansion.
                    let e3: [f64; 3] = grow(&[l, h], cc);
                    Exact { hi: r1, tail: grow(&e3, -r1), k: kp, no_tie: false }
                }
            }
        }
    };
    round_exact(x, fmt, rm)
}

/// Integer to floating point.
pub fn from_int(v: i128, fmt: Fmt, rm: u8) -> (u64, u32) {
    if v == 0 {
        return (0, 0);
    }
    let hi = v as f64;
    round_exact(Exact::new(hi, (v - hi as i128) as f64, 0), fmt, rm)
}

/// Double to single precision.
pub fn narrow(a: f64, snan: bool, rm: u8) -> (u64, u32) {
    narrow_to(a, snan, Fmt::S, rm)
}

/// Round a value to a narrower format (`a` is exact in f64).
pub fn narrow_to(a: f64, snan: bool, fmt: Fmt, rm: u8) -> (u64, u32) {
    if a.is_nan() {
        return (pack(fmt, f64::NAN), if snan { FLAG_NV } else { 0 });
    }
    if a == 0.0 || a.is_infinite() {
        return (pack(fmt, a), 0);
    }
    round_exact(Exact::new(a, 0.0, 0), fmt, rm)
}

/// Round to odd (`vfncvt.rod.f.f.w`): truncate, and set the lowest
/// significand bit of an inexact result. Overflow gives the largest finite
/// value (as round-toward-zero does) and still raises OF and NX.
pub fn narrow_odd(a: f64, snan: bool, fmt: Fmt) -> (u64, u32) {
    let (bits, fl) = narrow_to(a, snan, fmt, 1);
    if fl & FLAG_NX != 0 && fl & FLAG_OF == 0 {
        (bits | 1, fl)
    } else {
        (bits, fl)
    }
}

#[inline]
fn round_rm(x: f64, rm: u8) -> f64 {
    match rm {
        1 => x.trunc(),
        2 => x.floor(),
        3 => x.ceil(),
        4 => x.round(),
        _ => x.round_ties_even(),
    }
}

/// Floating point to integer with RISC-V saturation semantics (NaN converts
/// to the largest value; out-of-range values saturate and raise NV only).
/// 32-bit results are sign-extended. Returns (value, flags).
pub fn to_int(x: f64, rm: u8, signed: bool, bits: u32) -> (u64, u32) {
    let (min, max): (f64, f64) = match (signed, bits) {
        (true, 32) => (i32::MIN as f64, i32::MAX as f64),
        (false, 32) => (0.0, u32::MAX as f64),
        (true, _) => (i64::MIN as f64, 9_223_372_036_854_775_807.0),
        (false, _) => (0.0, 18_446_744_073_709_551_615.0),
    };
    let sat_max = match (signed, bits) {
        (true, 32) => i32::MAX as i64 as u64,
        (false, 32) => u64::MAX, // u32::MAX sign-extended
        (true, _) => i64::MAX as u64,
        (false, _) => u64::MAX,
    };
    let sat_min = match (signed, bits) {
        (true, 32) => i32::MIN as i64 as u64,
        (true, _) => i64::MIN as u64,
        (false, _) => 0,
    };
    if x.is_nan() {
        return (sat_max, FLAG_NV);
    }
    let r = round_rm(x, rm);
    let nx = if r != x { FLAG_NX } else { 0 };
    if r < min {
        return (sat_min, FLAG_NV);
    }
    // i64::MAX as f64 rounds up to 2^63, so use >= for the 64-bit bounds.
    let too_big = if bits == 64 { r >= max } else { r > max };
    if too_big {
        return (sat_max, FLAG_NV);
    }
    let v = match (signed, bits) {
        (true, 32) => r as i32 as i64 as u64,
        (false, 32) => r as u32 as i32 as i64 as u64,
        (true, _) => r as i64 as u64,
        (false, _) => r as u64,
    };
    (v, nx)
}

/// Floating point to an integer of `bits` (8, 16, 32 or 64) with RISC-V
/// saturation semantics; the result is the low `bits` bits (not extended).
pub fn to_int_w(x: f64, rm: u8, signed: bool, bits: u32) -> (u64, u32) {
    let m = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if bits >= 32 {
        let (v, f) = to_int(x, rm, signed, bits);
        return (v & m, f);
    }
    let (min, max) =
        if signed { (-((1i64 << (bits - 1)) as f64), ((1i64 << (bits - 1)) - 1) as f64) } else { (0.0, m as f64) };
    if x.is_nan() {
        return (max as i64 as u64 & m, FLAG_NV);
    }
    let r = round_rm(x, rm);
    if r < min {
        return (min as i64 as u64 & m, FLAG_NV);
    }
    if r > max {
        return (max as i64 as u64 & m, FLAG_NV);
    }
    (r as i64 as u64 & m, if r != x { FLAG_NX } else { 0 })
}

// ------------------------------------------------- format-generic helpers
// Operands and results here are raw bits of the format, without NaN boxing
// (the low 16, 32 or 64 bits). Used by the Zfh instructions and the vector
// unit, which handle all three formats alike.

impl Fmt {
    /// The format of `sew`-bit elements (16, 32 or 64).
    pub fn of_sew(sew: u32) -> Option<Fmt> {
        match sew {
            16 => Some(Fmt::H),
            32 => Some(Fmt::S),
            64 => Some(Fmt::D),
            _ => None,
        }
    }
    pub fn bits(self) -> u32 {
        match self {
            Fmt::H => 16,
            Fmt::S => 32,
            Fmt::D => 64,
        }
    }
    /// Canonical NaN bits.
    pub fn cnan(self) -> u64 {
        match self {
            Fmt::H => CNAN16 as u64,
            Fmt::S => CNAN32 as u64,
            Fmt::D => CNAN64,
        }
    }
    fn exp_mask(self) -> u64 {
        match self {
            Fmt::H => 0x7c00,
            Fmt::S => 0x7f80_0000,
            Fmt::D => 0x7ff0_0000_0000_0000,
        }
    }
    fn man_mask(self) -> u64 {
        match self {
            Fmt::H => 0x3ff,
            Fmt::S => 0x7f_ffff,
            Fmt::D => 0xf_ffff_ffff_ffff,
        }
    }
    pub fn sign_bit(self) -> u64 {
        1 << (self.bits() - 1)
    }
}

pub fn is_nan_bits(b: u64, f: Fmt) -> bool {
    b & f.exp_mask() == f.exp_mask() && b & f.man_mask() != 0
}

pub fn is_snan_bits(b: u64, f: Fmt) -> bool {
    is_nan_bits(b, f) && b & (f.man_mask() + 1) >> 1 == 0
}

/// Exact f64 value of `b`.
pub fn to_f64(b: u64, f: Fmt) -> f64 {
    match f {
        Fmt::H => f16_to_f64(b as u16),
        Fmt::S => f32::from_bits(b as u32) as f64,
        Fmt::D => f64::from_bits(b),
    }
}

/// `fclass` result for `b`.
pub fn fclass_bits(b: u64, f: Fmt) -> u64 {
    let neg = b & f.sign_bit() != 0;
    let (e, m) = (b & f.exp_mask(), b & f.man_mask());
    let bit = if e == f.exp_mask() {
        if m == 0 {
            if neg {
                0
            } else {
                7
            }
        } else if is_snan_bits(b, f) {
            8
        } else {
            9
        }
    } else if e == 0 {
        match (m == 0, neg) {
            (true, true) => 3,
            (true, false) => 4,
            (false, true) => 2,
            (false, false) => 5,
        }
    } else if neg {
        1
    } else {
        6
    };
    1 << bit
}

/// IEEE 754-2019 minimumNumber / maximumNumber (RISC-V fmin/fmax).
pub fn minmax_bits(a: u64, b: u64, f: Fmt, is_max: bool) -> (u64, u32) {
    let nv = if is_snan_bits(a, f) || is_snan_bits(b, f) { FLAG_NV } else { 0 };
    let (an, bn) = (is_nan_bits(a, f), is_nan_bits(b, f));
    let r = if an && bn {
        f.cnan()
    } else if an {
        b
    } else if bn {
        a
    } else {
        let (x, y) = (to_f64(a, f), to_f64(b, f));
        if x == y {
            // Equal values: only the signs of zeros can differ (-0 < +0).
            let a_neg = a & f.sign_bit() != 0;
            if a_neg == is_max {
                b
            } else {
                a
            }
        } else if (x > y) == is_max {
            a
        } else {
            b
        }
    };
    (r, nv)
}

/// Comparison kinds for [`compare_bits`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cmp {
    Eq,
    Lt,
    Le,
}

/// Quiet equality / signaling less-than and less-or-equal.
pub fn compare_bits(a: u64, b: u64, f: Fmt, c: Cmp) -> (bool, u32) {
    let any_nan = is_nan_bits(a, f) || is_nan_bits(b, f);
    let nv = if (c != Cmp::Eq && any_nan) || is_snan_bits(a, f) || is_snan_bits(b, f) { FLAG_NV } else { 0 };
    let (x, y) = (to_f64(a, f), to_f64(b, f));
    let r = match c {
        Cmp::Eq => x == y,
        Cmp::Lt => x < y,
        Cmp::Le => x <= y,
    };
    (r && !any_nan, nv)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RMS: [u8; 5] = [0, 1, 2, 3, 4];

    fn f32b(bits: u64) -> f32 {
        f32::from_bits(bits as u32)
    }

    #[test]
    fn add_rounding_modes_single() {
        // 1 + 2^-24 is exactly halfway between 1 and 1 + 2^-23.
        let a = 1.0f64;
        let b = 2f64.powi(-24);
        let up = 1.0 + 2f32.powi(-23);
        let want = [1.0f32, 1.0, 1.0, up, up]; // RNE (tie to even), RTZ, RDN, RUP, RMM
        for (rm, w) in RMS.iter().zip(want) {
            let (r, f) = add(a, b, false, Fmt::S, *rm);
            assert_eq!(f32b(r), w, "rm {rm}");
            assert_eq!(f, FLAG_NX, "rm {rm}");
        }
        // Negative: -1 - 2^-24.
        let want = [-1.0f32, -1.0, -up, -1.0, -up];
        for (rm, w) in RMS.iter().zip(want) {
            assert_eq!(f32b(add(-a, -b, false, Fmt::S, *rm).0), w, "rm {rm}");
        }
    }

    #[test]
    fn exact_cancellation_sign() {
        assert_eq!(add(1.5, -1.5, false, Fmt::D, 0).0, 0);
        assert_eq!(add(1.5, -1.5, false, Fmt::D, 2).0, (-0.0f64).to_bits());
        assert_eq!(add(0.0, -0.0, false, Fmt::D, 2).0, (-0.0f64).to_bits());
        assert_eq!(add(-0.0, -0.0, false, Fmt::D, 0).0, (-0.0f64).to_bits());
        assert_eq!(add(0.0, -0.0, false, Fmt::D, 0).0, 0);
    }

    #[test]
    fn add_near_the_top_of_the_range() {
        // -MAX + a with a ~ 2^1022 and odd: the exact sum is a tie, and the
        // two_sum residual overflowed (NaN), which used to flip the rounding.
        let a = f64::from_bits(0x7fda_4e44_c8d0_382b);
        let s = a - f64::MAX; // RNE result
        let lo = f64::from_bits(0xffe2_d8dd_9b97_e3e9);
        let hi = f64::from_bits(0xffe2_d8dd_9b97_e3ea); // larger magnitude
        assert!(s == lo || s == hi);
        for (rm, want) in [(0, s), (1, lo), (2, hi), (3, lo), (4, hi)] {
            assert_eq!(add(a, -f64::MAX, false, Fmt::D, rm), (want.to_bits(), FLAG_NX), "rm {rm}");
            assert_eq!(
                add(-a, f64::MAX, false, Fmt::D, rm).0,
                (-[s, lo, lo, hi, hi][rm as usize]).to_bits(),
                "rm {rm}"
            );
        }
        // Directed results must bracket the host sum for operands near ±MAX.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let a = f64::from_bits(0x7fd0_0000_0000_0000 | (x & 0x001f_ffff_ffff_ffff));
            let b = -f64::from_bits(0x7fef_ffff_ffff_ffff - (x >> 54));
            let host = a + b;
            let r = |rm| add(a, b, false, Fmt::D, rm).0;
            let (dn, up, tz, mm) = (f64::from_bits(r(2)), f64::from_bits(r(3)), r(1), r(4));
            if dn != up {
                assert_eq!(dn.next_up(), up, "a={a:e} b={b:e}");
            }
            assert!(dn <= host && host <= up, "a={a:e} b={b:e}");
            assert_eq!(f64::from_bits(tz), if host < 0.0 { up } else { dn }, "rtz a={a:e} b={b:e}");
            assert!(mm == dn.to_bits() || mm == up.to_bits(), "rmm a={a:e} b={b:e}");
        }
    }

    #[test]
    fn div_and_sqrt_directed() {
        let third_dn = 1.0f64 / 3.0; // 0x3fd5555555555555, below 1/3
        let (rtz, f) = div(1.0, 3.0, false, Fmt::D, 1);
        assert_eq!((f64::from_bits(rtz), f), (third_dn, FLAG_NX));
        assert_eq!(f64::from_bits(div(1.0, 3.0, false, Fmt::D, 3).0), third_dn.next_up());
        assert_eq!(div(1.0, 4.0, false, Fmt::D, 3), (0.25f64.to_bits(), 0));
        let s2 = 2f64.sqrt(); // 1.4142135623730951, above sqrt(2)
        assert_eq!(f64::from_bits(sqrt(2.0, false, Fmt::D, 0).0), s2);
        assert_eq!(f64::from_bits(sqrt(2.0, false, Fmt::D, 1).0), s2.next_down());
        assert_eq!(sqrt(4.0, false, Fmt::D, 2), (2f64.to_bits(), 0));
    }

    #[test]
    fn overflow_and_underflow() {
        let (r, f) = mul(f64::MAX, 2.0, false, Fmt::D, 0);
        assert_eq!((f64::from_bits(r), f), (f64::INFINITY, FLAG_OF | FLAG_NX));
        let (r, f) = mul(f64::MAX, 2.0, false, Fmt::D, 1);
        assert_eq!((f64::from_bits(r), f), (f64::MAX, FLAG_OF | FLAG_NX));
        let (r, _) = mul(-f64::MAX, 2.0, false, Fmt::D, 3);
        assert_eq!(f64::from_bits(r), -f64::MAX);
        // Single precision overflow to the largest finite value under RDN.
        let (r, f) = mul(f32::MAX as f64, 2.0, false, Fmt::S, 2);
        assert_eq!((f32b(r), f), (f32::MAX, FLAG_OF | FLAG_NX));
        // 2^-1000 * 2^-100 underflows to zero: UF | NX; RUP gives the smallest subnormal.
        let (r, f) = mul(2f64.powi(-1000), 2f64.powi(-100), false, Fmt::D, 0);
        assert_eq!((r, f), (0, FLAG_UF | FLAG_NX));
        let (r, _) = mul(2f64.powi(-1000), 2f64.powi(-100), false, Fmt::D, 3);
        assert_eq!(r, 1);
        // An exact subnormal result raises no flag.
        let (r, f) = mul(f64::MIN_POSITIVE, 0.5, false, Fmt::D, 0);
        assert_eq!((f64::from_bits(r), f), (f64::MIN_POSITIVE / 2.0, 0));
        // Subnormal tie: 3 * 2^-1074 / 2 = 1.5 ulp -> 2 ulp (RNE, RMM), 1 ulp (RTZ).
        assert_eq!(div(f64::from_bits(3), 2.0, false, Fmt::D, 0).0, 2);
        assert_eq!(div(f64::from_bits(3), 2.0, false, Fmt::D, 1).0, 1);
        assert_eq!(div(f64::from_bits(3), 2.0, false, Fmt::D, 4).0, 2);
        // Tininess after rounding: (2^-126)(1 - 2^-25) rounds to 2^-126 with an
        // unbounded exponent, so it is not tiny: NX only.
        let x = 2f64.powi(-126) * (1.0 - 2f64.powi(-25));
        assert_eq!(narrow(x, false, 0), ((f32::MIN_POSITIVE).to_bits() as u64, FLAG_NX));
        // (2^-126)(1 - 2^-24) is representable with 24 bits, so it is tiny; the
        // subnormal rounding still gives 2^-126 but UF is set.
        let x = 2f64.powi(-126) * (1.0 - 2f64.powi(-24));
        assert_eq!(narrow(x, false, 0), ((f32::MIN_POSITIVE).to_bits() as u64, FLAG_NX | FLAG_UF));
    }

    #[test]
    fn fma_cases() {
        // fma(inf, 0, qNaN) raises NV.
        assert_eq!(fma(f64::INFINITY, 0.0, f64::NAN, false, Fmt::D, 0), (CNAN64, FLAG_NV));
        // Single rounding: (1 + 2^-52)^2 - 1 = 2^-51 + 2^-104 exactly.
        let a = 1.0 + f64::EPSILON;
        // Not representable (54 significant bits): rounds to 2^-51, inexact.
        let (r, f) = fma(a, a, -1.0, false, Fmt::D, 0);
        assert_eq!((f64::from_bits(r), f), (2f64.powi(-51), FLAG_NX));
        let (r, f) = fma(a, a, -1.0, false, Fmt::D, 3);
        assert_eq!((f64::from_bits(r), f), (2f64.powi(-51).next_up(), FLAG_NX));
        // (1 + 2^-26)^2 - 1 = 2^-25 + 2^-52 is exact.
        let b = 1.0 + 2f64.powi(-26);
        assert_eq!(fma(b, b, -1.0, false, Fmt::D, 2), ((2f64.powi(-25) + 2f64.powi(-52)).to_bits(), 0));
        // Single precision: (1 + 2^-23)^2 - 1 = 2^-22 + 2^-46 needs 25 bits.
        let a = 1.0 + 2f64.powi(-23);
        assert_eq!(fma(a, a, -1.0, false, Fmt::S, 1), (2f32.powi(-22).to_bits() as u64, FLAG_NX));
        assert_eq!(fma(a, a, -1.0, false, Fmt::S, 3), (2f32.powi(-22).next_up().to_bits() as u64, FLAG_NX));
        // Tiny addend acts as a sticky bit.
        let (r, f) = fma(1.0, 1.0, 2f64.powi(-600), false, Fmt::D, 3);
        assert_eq!((f64::from_bits(r), f), (1.0f64.next_up(), FLAG_NX));
        let (r, _) = fma(2f64.powi(-600), 2f64.powi(-600), 1.0, false, Fmt::D, 2);
        assert_eq!(f64::from_bits(r), 1.0);
        let (r, _) = fma(-(2f64.powi(-600)), 2f64.powi(-600), 1.0, false, Fmt::D, 2);
        assert_eq!(f64::from_bits(r), 1.0f64.next_down());
    }

    #[test]
    fn int_conversions() {
        // 2^24 + 1 is not representable in binary32.
        let v = (1i128 << 24) + 1;
        assert_eq!(from_int(v, Fmt::S, 0), (16_777_216f32.to_bits() as u64, FLAG_NX));
        assert_eq!(from_int(v, Fmt::S, 3), (16_777_218f32.to_bits() as u64, FLAG_NX));
        assert_eq!(from_int(-v, Fmt::S, 2), ((-16_777_218f32).to_bits() as u64, FLAG_NX));
        assert_eq!(from_int(u64::MAX as i128, Fmt::D, 1), (0x43ef_ffff_ffff_ffff, FLAG_NX));
        assert_eq!(from_int(u64::MAX as i128, Fmt::D, 0), (0x43f0_0000_0000_0000, FLAG_NX));
        assert_eq!(from_int(i32::MIN as i128, Fmt::S, 0), ((i32::MIN as f32).to_bits() as u64, 0));
    }

    /// Cross-check against the host: round-to-nearest results must match the
    /// host operations, and the directed results must bracket them.
    #[test]
    fn random_consistency() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for i in 0..200_000 {
            // Random bit patterns with a bias towards nearby exponents.
            let mut a = f64::from_bits(next());
            let mut b = f64::from_bits(next());
            let mut c = f64::from_bits(next());
            if i % 2 == 0 {
                a = f64::from_bits((next() & 0x800f_ffff_ffff_ffff) | ((1023 + (next() % 64) - 32) << 52));
                b = f64::from_bits((next() & 0x800f_ffff_ffff_ffff) | ((1023 + (next() % 64) - 32) << 52));
                c = f64::from_bits((next() & 0x800f_ffff_ffff_ffff) | ((1023 + (next() % 128) - 64) << 52));
            }
            if a.is_nan() || b.is_nan() || c.is_nan() {
                continue;
            }
            let check = |name: &str, host: f64, f: &dyn Fn(u8) -> (u64, u32)| {
                let (rne, fl) = f(0);
                assert_eq!(rne, canon(host), "{name} RNE a={a:e} b={b:e} c={c:e}");
                let (dn, _) = f(2);
                let (upv, _) = f(3);
                let (tz, _) = f(1);
                let (dn, upv, tz) = (f64::from_bits(dn), f64::from_bits(upv), f64::from_bits(tz));
                if host.is_nan() {
                    return;
                }
                let inexact = fl & FLAG_NX != 0;
                if inexact {
                    assert!(dn < upv, "{name} bracket a={a:e} b={b:e} c={c:e}");
                    if dn.is_finite() && upv.is_finite() && fl & FLAG_OF == 0 {
                        assert_eq!(dn.next_up(), upv, "{name} adjacent a={a:e} b={b:e} c={c:e}");
                    }
                    assert!(host == dn || host == upv, "{name} nearest a={a:e} b={b:e} c={c:e}");
                    assert_eq!(tz, if dn.is_sign_negative() { upv } else { dn }, "{name} rtz");
                } else {
                    assert_eq!((dn.to_bits(), upv.to_bits()), (host.to_bits(), host.to_bits()), "{name} exact");
                }
            };
            check("add", a + b, &|rm| add(a, b, false, Fmt::D, rm));
            check("mul", a * b, &|rm| mul(a, b, false, Fmt::D, rm));
            check("div", a / b, &|rm| div(a, b, false, Fmt::D, rm));
            check("fma", a.mul_add(b, c), &|rm| fma(a, b, c, false, Fmt::D, rm));
            check("sqrt", a.abs().sqrt(), &|rm| sqrt(a.abs(), false, Fmt::D, rm));
            // Single precision: the f32 path must agree with host f32 arithmetic.
            let (x, y, z) = (a as f32, b as f32, c as f32);
            let (xd, yd, zd) = (x as f64, y as f64, z as f64);
            for (name, host, got) in [
                ("add.s", x + y, add(xd, yd, false, Fmt::S, 0).0),
                ("mul.s", x * y, mul(xd, yd, false, Fmt::S, 0).0),
                ("div.s", x / y, div(xd, yd, false, Fmt::S, 0).0),
                ("fma.s", x.mul_add(y, z), fma(xd, yd, zd, false, Fmt::S, 0).0),
                ("sqrt.s", x.abs().sqrt(), sqrt(xd.abs(), false, Fmt::S, 0).0),
            ] {
                let want = if host.is_nan() { CNAN32 as u64 } else { host.to_bits() as u64 };
                assert_eq!(got, want, "{name} x={x:e} y={y:e} z={z:e}");
            }
            // The f64 fma path rounding to single must agree with the f32 path.
            for rm in RMS {
                assert_eq!(
                    fma(xd, yd, zd, false, Fmt::S, rm),
                    fma_d_to_s(xd, yd, zd, rm),
                    "fma S vs D path x={x:e} y={y:e} z={z:e} rm={rm}"
                );
            }
        }
    }

    fn canon(x: f64) -> u64 {
        if x.is_nan() {
            CNAN64
        } else {
            x.to_bits()
        }
    }

    /// Single-precision fma computed through the double-precision expansion path.
    fn fma_d_to_s(a: f64, b: f64, c: f64, rm: u8) -> (u64, u32) {
        if a == 0.0 || b == 0.0 || c == 0.0 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return fma(a, b, c, false, Fmt::S, rm);
        }
        let (ma, ea) = split(a);
        let (mb, eb) = split(b);
        let (mc, ec) = split(c);
        let kp = ea + eb;
        let d = ec - kp;
        let h = ma * mb;
        let l = ma.mul_add(mb, -h);
        let cc = mc * pow2(d);
        let r1 = ma.mul_add(mb, cc);
        if r1 == 0.0 {
            return (pack(Fmt::S, cancel_zero(rm)), 0);
        }
        let e3: [f64; 3] = grow(&[l, h], cc);
        round_exact(Exact { hi: r1, tail: grow(&e3, -r1), k: kp, no_tie: false }, Fmt::S, rm)
    }
}
