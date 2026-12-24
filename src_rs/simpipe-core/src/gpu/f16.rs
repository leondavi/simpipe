//! Reduced-precision floating point: IEEE 754 binary16 (`f16`) and
//! bfloat16 (`bf16`), stored in 16 bits and packed two to a 32-bit register
//! (`.f16x2`, `.bf16x2`: element 0 in bits 0..15, element 1 in bits 16..31).
//!
//! Every operation is correctly rounded: the result is the exact result of
//! the operation rounded once to the 16-bit format (round to nearest, ties
//! to even, unless a conversion asks for another mode). The exact result is
//! formed in f64, where it is exact (a product of two 16-bit values has at
//! most 22 significant bits), or, for a sum, rounded *to odd*: truncated
//! toward zero with the last bit forced to one when anything was dropped.
//! With at least two more bits than the target format, rounding to odd and
//! then to the target gives the correctly rounded result (Boldo and
//! Melquiond, "Emulation of FMA and correctly rounded sums: proved
//! algorithms using rounding to odd", 2008).
//!
//! NaN results are the canonical NaN `0x7fff` (as `CANONICAL_NAN` for f32),
//! so results are bit-identical on every host.

use super::isa::Rnd;

/// A 16-bit floating-point format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    /// IEEE 754 binary16: 1 sign, 5 exponent and 10 fraction bits.
    F16,
    /// bfloat16: 1 sign, 8 exponent and 7 fraction bits (the upper half of
    /// an f32).
    Bf16,
}

/// The canonical NaN of both formats.
pub const HALF_NAN: u16 = 0x7fff;

impl Half {
    /// Stored fraction bits.
    #[inline]
    const fn frac_bits(self) -> u32 {
        match self {
            Half::F16 => 10,
            Half::Bf16 => 7,
        }
    }

    #[inline]
    const fn exp_bits(self) -> u32 {
        match self {
            Half::F16 => 5,
            Half::Bf16 => 8,
        }
    }

    #[inline]
    const fn bias(self) -> i32 {
        (1 << (self.exp_bits() - 1)) - 1
    }

    /// All-ones exponent field (infinities and NaNs).
    #[inline]
    const fn exp_max(self) -> u16 {
        ((1u32 << self.exp_bits()) - 1) as u16
    }

    /// Bit pattern of +infinity.
    #[inline]
    pub const fn inf(self) -> u16 {
        self.exp_max() << self.frac_bits()
    }

    /// Bit pattern of the largest finite value.
    #[inline]
    pub const fn max_finite(self) -> u16 {
        self.inf() - 1
    }

    #[inline]
    pub fn is_nan(self, h: u16) -> bool {
        h & 0x7fff > self.inf()
    }
}

/// The exact value of `h` (every 16-bit value is an f64).
pub fn to_f64(h: u16, fmt: Half) -> f64 {
    let fb = fmt.frac_bits();
    let e = (h >> fb) & fmt.exp_max();
    let f = (h & ((1 << fb) - 1)) as f64;
    let neg = h & 0x8000 != 0;
    let mag = if e == fmt.exp_max() {
        if f == 0.0 {
            f64::INFINITY
        } else {
            return f64::NAN;
        }
    } else if e == 0 {
        f * pow2(1 - fmt.bias() - fb as i32)
    } else {
        (f + pow2(fb as i32)) * pow2(e as i32 - fmt.bias() - fb as i32)
    };
    if neg {
        -mag
    } else {
        mag
    }
}

/// 2^e for the exponents used here (exact).
#[inline]
fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Round `x` to the 16-bit format with rounding mode `rnd` (`Rnd::None`
/// means to nearest, ties to even). Overflow gives infinity or the largest
/// finite value as IEEE 754 prescribes for the mode; NaN gives `HALF_NAN`.
pub fn from_f64(x: f64, fmt: Half, rnd: Rnd) -> u16 {
    if x.is_nan() {
        return HALF_NAN;
    }
    let neg = x.is_sign_negative();
    let sign: u16 = if neg { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_infinite() {
        return sign | fmt.inf();
    }
    if a == 0.0 {
        return sign;
    }
    // a = mant * 2^exp exactly.
    let bits = a.to_bits();
    let ef = (bits >> 52) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp) = if ef == 0 { (frac, -1074) } else { (frac | (1u64 << 52), ef - 1075) };
    let p = fmt.frac_bits() as i32 + 1;
    let emin = 1 - fmt.bias();
    let msb = 63 - mant.leading_zeros() as i32;
    let e_unb = exp + msb;
    // The result is n * 2^q with n < 2^p.
    let mut q = e_unb.max(emin) - (p - 1);
    let shift = q - exp;
    let (mut n, rem, half) = if shift <= 0 {
        (mant << (-shift) as u32, 0u64, 1u64)
    } else if shift >= 64 {
        // Far below the smallest subnormal: only the sticky bit is left
        // (`rem` stands in for any nonzero remainder below one half).
        (0, 1, u64::MAX)
    } else {
        (mant >> shift, mant & ((1u64 << shift) - 1), 1u64 << (shift - 1))
    };
    let up = match rnd {
        Rnd::None | Rnd::Nearest => rem > half || (rem == half && rem != 0 && n & 1 == 1),
        Rnd::Zero => false,
        Rnd::Up => rem != 0 && !neg,
        Rnd::Down => rem != 0 && neg,
    };
    if up {
        n += 1;
    }
    if n >> p != 0 {
        n >>= 1;
        q += 1;
    }
    if n == 0 {
        return sign;
    }
    let fb = fmt.frac_bits();
    let efield = if n >> (p - 1) != 0 { q + (p - 1) + fmt.bias() } else { 0 };
    if efield >= fmt.exp_max() as i32 {
        // Overflow: infinity, or the largest finite value when the mode
        // rounds toward zero for this sign.
        let to_inf = match rnd {
            Rnd::None | Rnd::Nearest => true,
            Rnd::Zero => false,
            Rnd::Up => !neg,
            Rnd::Down => neg,
        };
        return sign | if to_inf { fmt.inf() } else { fmt.max_finite() };
    }
    sign | ((efield as u16) << fb) | (n as u16 & ((1 << fb) - 1))
}

/// `h` widened to f32 (exact; NaN becomes the canonical f32 NaN).
pub fn to_f32_bits(h: u16, fmt: Half) -> u32 {
    let v = to_f64(h, fmt);
    if v.is_nan() {
        super::sm::CANONICAL_NAN
    } else {
        (v as f32).to_bits()
    }
}

/// The f32 with bits `x` rounded to the 16-bit format.
pub fn from_f32_bits(x: u32, fmt: Half, rnd: Rnd) -> u16 {
    from_f64(f32::from_bits(x) as f64, fmt, rnd)
}

/// `a + b` rounded to odd: the exact sum truncated toward zero, with the
/// last bit set if that dropped anything. Exact for the finite operands used
/// here (no f64 overflow or underflow).
fn add_odd(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    // Two-sum: s + err == a + b exactly.
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    if err == 0.0 {
        return s;
    }
    // s was rounded away from zero when err points back toward zero.
    let t = if (err > 0.0) == (s > 0.0) { s } else { f64::from_bits(s.to_bits() - 1) };
    f64::from_bits(t.to_bits() | 1)
}

/// IEEE minNum / maxNum on 16-bit values: a NaN operand yields the other
/// one, and -0 is below +0.
fn minmax(a: u16, b: u16, fmt: Half, min: bool) -> u16 {
    match (fmt.is_nan(a), fmt.is_nan(b)) {
        (true, true) => return HALF_NAN,
        (true, false) => return b,
        (false, true) => return a,
        _ => {}
    }
    let (x, y) = (to_f64(a, fmt), to_f64(b, fmt));
    if x < y {
        if min {
            a
        } else {
            b
        }
    } else if y < x {
        if min {
            b
        } else {
            a
        }
    } else if min {
        a | b
    } else {
        a & b
    }
}

/// Element-wise operations on one 16-bit value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfOp {
    Add,
    Sub,
    Mul,
    Fma,
    Min,
    Max,
    Neg,
    Abs,
}

/// One 16-bit operation: `a op b` (`a * b + c` for `Fma`), correctly rounded
/// to nearest even.
pub fn half_op(op: HalfOp, fmt: Half, a: u16, b: u16, c: u16) -> u16 {
    let v = |h: u16| to_f64(h, fmt);
    let r = |x: f64| from_f64(x, fmt, Rnd::Nearest);
    match op {
        HalfOp::Add => r(add_odd(v(a), v(b))),
        HalfOp::Sub => r(add_odd(v(a), -v(b))),
        // Exact in f64: at most 22 significant bits, well inside its range.
        HalfOp::Mul => r(v(a) * v(b)),
        HalfOp::Fma => {
            let p = v(a) * v(b);
            if p.is_nan() || v(c).is_nan() {
                return HALF_NAN;
            }
            r(add_odd(p, v(c)))
        }
        HalfOp::Min => minmax(a, b, fmt, true),
        HalfOp::Max => minmax(a, b, fmt, false),
        // Sign-bit operations, also on NaN (as for f32).
        HalfOp::Neg => a ^ 0x8000,
        HalfOp::Abs => a & 0x7fff,
    }
}

/// The operation on both elements of packed registers.
pub fn packed_op(op: HalfOp, fmt: Half, a: u32, b: u32, c: u32) -> u32 {
    let lo = half_op(op, fmt, a as u16, b as u16, c as u16) as u32;
    let hi = half_op(op, fmt, (a >> 16) as u16, (b >> 16) as u16, (c >> 16) as u16) as u32;
    lo | (hi << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (xorshift64*).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    /// Reference rounding to nearest-even by search: `cands` are the finite
    /// non-negative values of a format as (exact scaled integer, bits),
    /// sorted, followed by the value one step past the largest finite one
    /// standing for infinity. `v` is the exact value in the same scale.
    fn nearest(cands: &[(i128, u16)], v: i128) -> u16 {
        let sign = if v < 0 { 0x8000 } else { 0 };
        let m = v.abs();
        let i = cands.partition_point(|&(c, _)| c < m);
        if i == 0 {
            return sign | cands[0].1;
        }
        if i == cands.len() {
            return sign | cands[i - 1].1;
        }
        let (lo, hi) = (cands[i - 1], cands[i]);
        let r = match (m - lo.0).cmp(&(hi.0 - m)) {
            std::cmp::Ordering::Less => lo.1,
            std::cmp::Ordering::Greater => hi.1,
            std::cmp::Ordering::Equal => {
                if lo.1 & 1 == 0 {
                    lo.1
                } else {
                    hi.1
                }
            }
        };
        sign | r
    }

    /// f16 values as integers in units of 2^-48 (products of two values are
    /// exact in these units), plus the infinity stand-in 2^16.
    fn f16_cands() -> Vec<(i128, u16)> {
        let mut v: Vec<(i128, u16)> =
            (0..0x7c00u16).map(|h| (((to_f64(h, Half::F16) * pow2(24)) as i128) << 24, h)).collect();
        v.push((1i128 << (16 + 48), 0x7c00));
        v
    }

    fn f16_scaled(h: u16) -> i128 {
        ((to_f64(h, Half::F16) * pow2(24)) as i128) << 24
    }

    #[test]
    fn decoding_known_values() {
        let f = |h| to_f64(h, Half::F16);
        assert_eq!(f(0x3c00), 1.0);
        assert_eq!(f(0xc000), -2.0);
        assert_eq!(f(0x7bff), 65504.0);
        assert_eq!(f(0x0400), pow2(-14));
        assert_eq!(f(0x0001), pow2(-24));
        assert_eq!(f(0x7c00), f64::INFINITY);
        assert!(f(0x7e00).is_nan());
        // bf16 is the upper half of an f32, exhaustively.
        for h in 0..=u16::MAX {
            let x = f32::from_bits((h as u32) << 16);
            let v = to_f64(h, Half::Bf16);
            assert!(x.is_nan() && v.is_nan() || v == x as f64, "{h:#x}");
        }
        // f16 -> f32 -> f16 is the identity on non-NaN values.
        for h in 0..=u16::MAX {
            if !Half::F16.is_nan(h) {
                assert_eq!(from_f32_bits(to_f32_bits(h, Half::F16), Half::F16, Rnd::Nearest), h);
            }
        }
        assert_eq!(to_f32_bits(0x7e01, Half::F16), crate::gpu::sm::CANONICAL_NAN);
    }

    /// f32 -> f16 against the search reference: every f16 value, the
    /// midpoints to its neighbours and one f32 step either side of them,
    /// plus random f32 patterns.
    #[test]
    fn f32_to_f16_rounds_to_nearest_even() {
        let cands = f16_cands();
        let check = |x: f32| {
            let got = from_f32_bits(x.to_bits(), Half::F16, Rnd::Nearest);
            if x.is_nan() {
                assert_eq!(got, HALF_NAN);
                return;
            }
            // Values beyond 2^17 are infinite either way; below 2^-50 they
            // are zero (exact in units of 2^-48 otherwise only near f16).
            let a = (x as f64).abs();
            let want = if a >= 131072.0 {
                (if x < 0.0 { 0x8000 } else { 0 }) | 0x7c00
            } else if a < pow2(-60) {
                if x.is_sign_negative() {
                    0x8000
                } else {
                    0
                }
            } else {
                // Exact in units of 2^-100 (an f32 here has its lowest bit
                // at 2^-83 or above); compare in that scale.
                let scale = |v: f64| -> i128 { (v * pow2(100)) as i128 };
                let c: Vec<(i128, u16)> = cands.iter().map(|&(s, h)| (s << 52, h)).collect();
                let v = if x < 0.0 { -scale(a) } else { scale(a) };
                let r = nearest(&c, v);
                if r & 0x7fff == 0 && x.is_sign_negative() {
                    0x8000
                } else {
                    r
                }
            };
            assert_eq!(got, want, "{x:e} ({:#x})", x.to_bits());
        };
        for h in 0..0x7c00u16 {
            let x = to_f64(h, Half::F16);
            let next = to_f64(h + 1, Half::F16);
            let next = if next.is_infinite() { 65536.0 } else { next };
            let mid = ((x + next) / 2.0) as f32;
            for v in [x as f32, mid, f32::from_bits(mid.to_bits() + 1), f32::from_bits(mid.to_bits() - 1)] {
                check(v);
                check(-v);
            }
        }
        let mut rng = Rng(0x1234_5678);
        for _ in 0..200_000 {
            check(f32::from_bits(rng.next() as u32));
        }
        for x in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 65520.0, 65519.996, 1e-10] {
            check(x);
        }
    }

    /// The directed modes round as their names say, saturating at the
    /// largest finite value when they round toward zero.
    #[test]
    fn directed_rounding_and_overflow() {
        let one_third = 1.0f32 / 3.0;
        let r = |x: f32, m| from_f32_bits(x.to_bits(), Half::F16, m);
        let (dn, up) = (r(one_third, Rnd::Down), r(one_third, Rnd::Up));
        assert_eq!(up, dn + 1);
        assert!(to_f64(dn, Half::F16) < one_third as f64 && to_f64(up, Half::F16) > one_third as f64);
        assert_eq!(r(one_third, Rnd::Zero), dn);
        assert_eq!(r(-one_third, Rnd::Zero), 0x8000 | dn);
        assert_eq!(r(-one_third, Rnd::Down), 0x8000 | up);
        assert_eq!(r(1e6, Rnd::Nearest), 0x7c00);
        assert_eq!(r(1e6, Rnd::Zero), 0x7bff);
        assert_eq!(r(1e6, Rnd::Down), 0x7bff);
        assert_eq!(r(-1e6, Rnd::Up), 0xfbff);
        assert_eq!(r(-1e6, Rnd::Down), 0xfc00);
        // Below half the smallest subnormal: zero, or the subnormal upward.
        assert_eq!(r(1e-9, Rnd::Nearest), 0);
        assert_eq!(r(1e-9, Rnd::Up), 1);
        assert_eq!(r(-1e-30, Rnd::Down), 0x8001);
        assert_eq!(from_f32_bits(0x7f7f_ffff, Half::Bf16, Rnd::Nearest), 0x7f80);
        assert_eq!(from_f32_bits(0x7f7f_ffff, Half::Bf16, Rnd::Zero), 0x7f7f);
    }

    /// f32 -> bf16 against the classic bit-level rounding (add 0x7fff plus
    /// the lowest kept bit, keep the upper half) on a dense sample of all
    /// f32 patterns.
    #[test]
    fn f32_to_bf16_rounds_to_nearest_even() {
        let mut x: u32 = 0;
        loop {
            let got = from_f32_bits(x, Half::Bf16, Rnd::Nearest);
            let want = if f32::from_bits(x).is_nan() {
                HALF_NAN
            } else {
                (x.wrapping_add(0x7fff + ((x >> 16) & 1)) >> 16) as u16
            };
            assert_eq!(got, want, "{x:#x}");
            match x.checked_add(251) {
                Some(n) => x = n,
                None => break,
            }
        }
    }

    /// f16 add, sub, mul and fma against exact integer arithmetic rounded
    /// by search, on random operands and special values.
    #[test]
    fn f16_arithmetic_is_correctly_rounded() {
        let cands = f16_cands();
        let mut rng = Rng(0x9e37_79b9);
        let specials: [u16; 10] = [0, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x3c01, 0x7bff, 0xfbff, 0x3555];
        let pick = |rng: &mut Rng| -> u16 {
            let r = rng.next();
            if r.is_multiple_of(8) {
                specials[(r >> 8) as usize % specials.len()]
            } else {
                // Finite values only (infinities and NaN are checked below).
                let h = (r >> 16) as u16;
                if h & 0x7c00 == 0x7c00 {
                    h & 0xbbff
                } else {
                    h
                }
            }
        };
        for _ in 0..300_000 {
            let (a, b, c) = (pick(&mut rng), pick(&mut rng), pick(&mut rng));
            let (sa, sb, sc) = (f16_scaled(a), f16_scaled(b), f16_scaled(c));
            // In units of 2^-48: a*b is (sa >> 24) * (sb >> 24).
            let prod = (sa >> 24) * (sb >> 24);
            let fix_zero = |r: u16, exact: i128, neg_zero: bool| {
                if exact == 0 {
                    if neg_zero {
                        0x8000
                    } else {
                        0
                    }
                } else {
                    r
                }
            };
            let neg = |h: u16| h & 0x8000 != 0;
            let add = fix_zero(nearest(&cands, sa + sb), sa + sb, neg(a) && neg(b));
            assert_eq!(half_op(HalfOp::Add, Half::F16, a, b, 0), add, "{a:#x} + {b:#x}");
            let sub = fix_zero(nearest(&cands, sa - sb), sa - sb, neg(a) && !neg(b));
            assert_eq!(half_op(HalfOp::Sub, Half::F16, a, b, 0), sub, "{a:#x} - {b:#x}");
            let mul = nearest(&cands, prod);
            let zero = if neg(a) != neg(b) { 0x8000 } else { 0 };
            let mul = if mul & 0x7fff == 0 { zero } else { mul };
            assert_eq!(half_op(HalfOp::Mul, Half::F16, a, b, 0), mul, "{a:#x} * {b:#x}");
            let fma_exact = prod + sc;
            let pneg = neg(a) != neg(b);
            let fma = if fma_exact == 0 {
                // An exact zero sum is +0 unless both addends are -0 / negative zero.
                if pneg && neg(c) && prod == 0 && sc == 0 {
                    0x8000
                } else {
                    0
                }
            } else {
                let r = nearest(&cands, fma_exact);
                if r & 0x7fff == 0 {
                    if fma_exact < 0 {
                        0x8000
                    } else {
                        0
                    }
                } else {
                    r
                }
            };
            assert_eq!(half_op(HalfOp::Fma, Half::F16, a, b, c), fma, "fma({a:#x}, {b:#x}, {c:#x})");
        }
        // Special values.
        let (inf, ninf) = (0x7c00u16, 0xfc00u16);
        assert_eq!(half_op(HalfOp::Add, Half::F16, inf, ninf, 0), HALF_NAN);
        assert_eq!(half_op(HalfOp::Mul, Half::F16, inf, 0, 0), HALF_NAN);
        assert_eq!(half_op(HalfOp::Fma, Half::F16, 0x7bff, 0x7bff, ninf), ninf);
        assert_eq!(half_op(HalfOp::Fma, Half::F16, inf, 0x3c00, ninf), HALF_NAN);
        assert_eq!(half_op(HalfOp::Add, Half::F16, 0x7bff, 0x7bff, 0), inf);
        assert_eq!(half_op(HalfOp::Min, Half::F16, 0x7e00, 0x3c00, 0), 0x3c00);
        assert_eq!(half_op(HalfOp::Max, Half::F16, 0x8000, 0x0000, 0), 0x0000);
        assert_eq!(half_op(HalfOp::Min, Half::F16, 0x8000, 0x0000, 0), 0x8000);
        assert_eq!(half_op(HalfOp::Neg, Half::F16, 0x3c00, 0, 0), 0xbc00);
        assert_eq!(half_op(HalfOp::Abs, Half::F16, 0xbc00, 0, 0), 0x3c00);
    }

    /// bf16 arithmetic against exact integer arithmetic for operands with
    /// exponents in [-20, 20] (results stay normal, scaled by 2^54 they fit
    /// in an i128), rounded by search over the bf16 values of that range.
    #[test]
    fn bf16_arithmetic_is_correctly_rounded() {
        let scaled = |h: u16| -> i128 { (to_f64(h, Half::Bf16) * pow2(54)) as i128 };
        let mut cands: Vec<(i128, u16)> = Vec::new();
        cands.push((0, 0));
        // bf16 values from 2^-60 to 2^50 (exponent fields 67..=177).
        for h in (67u16 << 7)..(178u16 << 7) {
            cands.push(((to_f64(h, Half::Bf16) * pow2(54)) as i128, h));
        }
        let mut rng = Rng(0xdead_beef);
        let pick = |rng: &mut Rng| -> u16 {
            let r = rng.next();
            let e = 107 + (r % 41) as u16; // unbiased exponent -20..=20
            let sign = ((r >> 8) & 1) as u16;
            (sign << 15) | (e << 7) | ((r >> 16) as u16 & 0x7f)
        };
        for _ in 0..300_000 {
            let (a, b, c) = (pick(&mut rng), pick(&mut rng), pick(&mut rng));
            let (sa, sb, sc) = (scaled(a), scaled(b), scaled(c));
            let prod = (scaled(a) >> 27) * (scaled(b) >> 27);
            let fix = |r: u16, exact: i128| if exact == 0 { 0 } else { r };
            assert_eq!(half_op(HalfOp::Add, Half::Bf16, a, b, 0), fix(nearest(&cands, sa + sb), sa + sb));
            assert_eq!(half_op(HalfOp::Sub, Half::Bf16, a, b, 0), fix(nearest(&cands, sa - sb), sa - sb));
            assert_eq!(half_op(HalfOp::Mul, Half::Bf16, a, b, 0), nearest(&cands, prod), "{a:#x} * {b:#x}");
            assert_eq!(
                half_op(HalfOp::Fma, Half::Bf16, a, b, c),
                fix(nearest(&cands, prod + sc), prod + sc),
                "fma({a:#x}, {b:#x}, {c:#x})"
            );
        }
    }

    #[test]
    fn packed_operations_act_on_both_halves() {
        // {1.0, 2.0} + {0.5, -3.0} = {1.5, -1.0}
        let a = 0x4000_3c00u32;
        let b = 0xc200_3800u32;
        assert_eq!(packed_op(HalfOp::Add, Half::F16, a, b, 0), 0xbc00_3e00);
        // bf16 {1.0, -2.0} * {3.0, 0.5} = {3.0, -1.0}
        let a = 0xc000_3f80u32;
        let b = 0x3f00_4040u32;
        assert_eq!(packed_op(HalfOp::Mul, Half::Bf16, a, b, 0), 0xbf80_4040);
    }
}
