//! x87 80-bit extended-precision arithmetic in software.
//!
//! Every operation is exact: it forms the infinitely precise result (or
//! enough of it, with a sticky bit) in 128-bit integer arithmetic and rounds
//! it once to the destination with the requested rounding control and
//! precision. Exception flags follow the x87 masked responses: invalid
//! operation (including the 387 "unsupported" encodings: unnormals,
//! pseudo-NaNs and pseudo-infinities), denormal operand, zero divide,
//! overflow, underflow (tiny and inexact, tininess detected after rounding as
//! on x86) and precision. [`Env::c1`] reports whether the last rounding
//! incremented the significand, the value the FPU writes to C1.
//!
//! NaN results follow the x87 rules: a signaling NaN is quieted and raises
//! invalid; with two NaN operands the one with the larger significand wins
//! (a quiet NaN beats a signaling one); invalid operations without a NaN
//! operand return the real indefinite.

/// Invalid operation.
pub const IE: u16 = 0x01;
/// Denormal operand.
pub const DE: u16 = 0x02;
/// Zero divide.
pub const ZE: u16 = 0x04;
/// Overflow.
pub const OE: u16 = 0x08;
/// Underflow.
pub const UE: u16 = 0x10;
/// Precision (inexact).
pub const PE: u16 = 0x20;

const BIAS: i32 = 16383;
/// Exponent offset of an unpacked value: `sig * 2^(exp - UNPACK)`.
const UNPACK: i32 = BIAS + 63;
const QUIET: u64 = 1 << 62;
const INT_BIT: u64 = 1 << 63;

/// An 80-bit extended-precision value: sign and 15-bit biased exponent in
/// `se`, 64-bit significand with an explicit integer bit in `sig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct F80 {
    pub se: u16,
    pub sig: u64,
}

/// Operand class, with the 387+ interpretation of the non-canonical encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Zero,
    /// Exponent 0 and a non-zero significand (pseudo-denormals included).
    Denormal,
    Normal,
    Inf,
    QNan,
    SNan,
    /// Unnormal, pseudo-NaN or pseudo-infinity: an invalid operand.
    Unsupported,
}

impl F80 {
    pub const ZERO: F80 = F80 { se: 0, sig: 0 };
    pub const ONE: F80 = F80 { se: 0x3fff, sig: INT_BIT };
    /// The real indefinite (default quiet NaN).
    pub const INDEFINITE: F80 = F80 { se: 0xffff, sig: 0xc000_0000_0000_0000 };

    #[inline]
    pub fn new(sign: bool, exp: u16, sig: u64) -> F80 {
        F80 { se: ((sign as u16) << 15) | (exp & 0x7fff), sig }
    }
    #[inline]
    pub fn sign(self) -> bool {
        self.se & 0x8000 != 0
    }
    #[inline]
    pub fn exp(self) -> u16 {
        self.se & 0x7fff
    }
    #[inline]
    pub fn negate(self) -> F80 {
        F80 { se: self.se ^ 0x8000, sig: self.sig }
    }
    #[inline]
    pub fn abs(self) -> F80 {
        F80 { se: self.se & 0x7fff, sig: self.sig }
    }
    #[inline]
    pub fn inf(sign: bool) -> F80 {
        F80::new(sign, 0x7fff, INT_BIT)
    }
    #[inline]
    pub fn zero(sign: bool) -> F80 {
        F80::new(sign, 0, 0)
    }

    pub fn from_bytes(b: &[u8; 10]) -> F80 {
        F80 { sig: u64::from_le_bytes(b[..8].try_into().unwrap()), se: u16::from_le_bytes([b[8], b[9]]) }
    }
    pub fn to_bytes(self) -> [u8; 10] {
        let mut b = [0u8; 10];
        b[..8].copy_from_slice(&self.sig.to_le_bytes());
        b[8..].copy_from_slice(&self.se.to_le_bytes());
        b
    }

    pub fn class(self) -> Class {
        let e = self.exp();
        let int = self.sig & INT_BIT != 0;
        if e == 0x7fff {
            if !int {
                Class::Unsupported
            } else if self.sig << 1 == 0 {
                Class::Inf
            } else if self.sig & QUIET != 0 {
                Class::QNan
            } else {
                Class::SNan
            }
        } else if e == 0 {
            if self.sig == 0 {
                Class::Zero
            } else {
                Class::Denormal
            }
        } else if int {
            Class::Normal
        } else {
            Class::Unsupported
        }
    }

    #[inline]
    pub fn is_nan(self) -> bool {
        matches!(self.class(), Class::QNan | Class::SNan)
    }

    /// Finite non-zero value as `(sign, exp, sig)` with `sig` normalized
    /// (bit 63 set): the value is `sig * 2^(exp - 16383 - 63)`. Denormals get
    /// an exponent below 1; a pseudo-denormal is read with exponent 1.
    fn unpack(self) -> (bool, i32, u64) {
        let e = self.exp() as i32;
        if e == 0 {
            if self.sig & INT_BIT != 0 {
                return (self.sign(), 1, self.sig);
            }
            let lz = self.sig.leading_zeros();
            return (self.sign(), 1 - lz as i32, self.sig << lz);
        }
        (self.sign(), e, self.sig)
    }

    #[inline]
    fn quiet(self) -> F80 {
        F80 { se: self.se, sig: self.sig | QUIET }
    }
}

/// Rounding environment: rounding control (x87 RC: 0 nearest-even, 1 down,
/// 2 up, 3 toward zero), the destination format of the operations that
/// precision control applies to (extended with 24, 53 or 64 bits, or an SSE
/// binary32/binary64 format), and the accumulated flags.
#[derive(Clone, Copy, Debug)]
pub struct Env {
    pub rc: u8,
    pub fmt: Fmt,
    pub flags: u16,
    /// The last rounding was inexact and incremented the significand.
    pub c1: bool,
    /// The last result was tiny (before the masked underflow response), for
    /// callers that unmask underflow.
    pub tiny: bool,
}

impl Env {
    /// Extended format with `prec` bits of precision.
    pub fn new(rc: u8, prec: u32) -> Env {
        Env::with_fmt(rc, Fmt::ext(prec))
    }
    pub fn with_fmt(rc: u8, fmt: Fmt) -> Env {
        Env { rc, fmt, flags: 0, c1: false, tiny: false }
    }
}

/// Destination format: precision (bits, leading bit included) and the
/// unbiased exponent range of normal numbers.
#[derive(Clone, Copy, Debug)]
pub struct Fmt {
    pub p: u32,
    pub emin: i32,
    pub emax: i32,
}

impl Fmt {
    pub const fn ext(p: u32) -> Fmt {
        Fmt { p, emin: 1 - BIAS, emax: BIAS }
    }
    pub const DOUBLE: Fmt = Fmt { p: 53, emin: -1022, emax: 1023 };
    pub const SINGLE: Fmt = Fmt { p: 24, emin: -126, emax: 127 };
}

/// A rounded finite result `q * 2^scale` (`q < 2^p`; below `2^(p-1)` only
/// for subnormal results), or an infinity.
#[derive(Clone, Copy, Debug)]
struct Rounded {
    sign: bool,
    q: u64,
    scale: i32,
    inf: bool,
}

/// `m >> sh` with the half bit and the sticky bit of the discarded part.
#[inline]
fn split(m: u128, sh: u32) -> (u128, bool, bool) {
    if sh == 0 {
        (m, false, false)
    } else if sh > 128 {
        (0, false, m != 0)
    } else if sh == 128 {
        (0, m >> 127 != 0, m << 1 != 0)
    } else {
        let rest = m & ((1u128 << sh) - 1);
        (m >> sh, rest >> (sh - 1) != 0, rest & ((1u128 << (sh - 1)) - 1) != 0)
    }
}

/// Whether rounding control `rc` increments the truncated magnitude.
#[inline]
fn increment(rc: u8, sign: bool, odd: bool, half: bool, sticky: bool) -> bool {
    match rc & 3 {
        0 => half && (sticky || odd),
        1 => sign && (half || sticky),
        2 => !sign && (half || sticky),
        _ => false,
    }
}

/// Round `m * 2^(e - 127)` (`m` normalized: bit 127 set, so `e` is the
/// unbiased exponent of the leading bit) to format `f`.
fn round(sign: bool, e: i32, m: u128, f: Fmt, env: &mut Env) -> Rounded {
    let p = f.p;
    env.c1 = false;
    env.tiny = false;
    if e >= f.emin {
        let (q0, half, sticky) = split(m, 128 - p);
        let inc = increment(env.rc, sign, q0 & 1 != 0, half, sticky);
        let mut q = q0 + inc as u128;
        let mut e = e;
        if q >> p != 0 {
            q >>= 1;
            e += 1;
        }
        if e > f.emax {
            env.flags |= OE | PE;
            let to_inf = match env.rc & 3 {
                0 => true,
                1 => sign,
                2 => !sign,
                _ => false,
            };
            env.c1 = to_inf;
            if to_inf {
                return Rounded { sign, q: 0, scale: 0, inf: true };
            }
            let q = if p == 64 { u64::MAX } else { (1u64 << p) - 1 };
            return Rounded { sign, q, scale: f.emax - (p as i32 - 1), inf: false };
        }
        if half || sticky {
            env.flags |= PE;
            env.c1 = inc;
        }
        return Rounded { sign, q: q as u64, scale: e - (p as i32 - 1), inf: false };
    }
    // Tiny before rounding. Tininess is detected after rounding: the result
    // is not tiny if rounding to p bits with an unbounded exponent reaches
    // 2^emin.
    let (q0, half, sticky) = split(m, 128 - p);
    let inc = increment(env.rc, sign, q0 & 1 != 0, half, sticky);
    let tiny = !(e == f.emin - 1 && (q0 + inc as u128) >> p != 0);
    let sh = (128 - p) as i64 + (f.emin - e) as i64;
    let (q0, half, sticky) = split(m, sh.min(129) as u32);
    let inc = increment(env.rc, sign, q0 & 1 != 0, half, sticky);
    let q = q0 + inc as u128;
    env.tiny = tiny;
    if half || sticky {
        env.flags |= PE;
        if tiny {
            env.flags |= UE;
        }
        env.c1 = inc;
    }
    Rounded { sign, q: q as u64, scale: f.emin - (p as i32 - 1), inf: false }
}

fn pack80(r: Rounded) -> F80 {
    if r.inf {
        return F80::inf(r.sign);
    }
    if r.q == 0 {
        return F80::zero(r.sign);
    }
    let lz = r.q.leading_zeros();
    let e = r.scale + 63 - lz as i32;
    if e >= 1 - BIAS {
        F80::new(r.sign, (e + BIAS) as u16, r.q << lz)
    } else {
        // Extended denormal: the significand is q scaled to 2^(1 - 16383 - 63).
        F80::new(r.sign, 0, r.q << (r.scale + UNPACK - 1))
    }
}

/// Normalize and round the exact value `m * 2^e2` to format `f`.
fn finish(sign: bool, e2: i32, m: u128, f: Fmt, env: &mut Env) -> F80 {
    if m == 0 {
        env.c1 = false;
        env.tiny = false;
        return F80::zero(sign);
    }
    let lz = m.leading_zeros();
    let e = e2 + 127 - lz as i32;
    let r = round(sign, e, m << lz, f, env);
    pack80(r)
}

/// Result for operands that include a NaN or an unsupported encoding.
fn special2(a: F80, b: F80, env: &mut Env) -> Option<F80> {
    let (ca, cb) = (a.class(), b.class());
    if ca == Class::Unsupported || cb == Class::Unsupported {
        env.flags |= IE;
        return Some(F80::INDEFINITE);
    }
    let (na, nb) = (matches!(ca, Class::QNan | Class::SNan), matches!(cb, Class::QNan | Class::SNan));
    if !na && !nb {
        return None;
    }
    if ca == Class::SNan || cb == Class::SNan {
        env.flags |= IE;
    }
    Some(propagate(a, b, na, nb))
}

fn propagate(a: F80, b: F80, na: bool, nb: bool) -> F80 {
    if na && nb {
        let (qa, qb) = (a.sig & QUIET != 0, b.sig & QUIET != 0);
        if qa != qb {
            return if qa { a } else { b.quiet() };
        }
        let (ma, mb) = (a.sig & !(INT_BIT | QUIET), b.sig & !(INT_BIT | QUIET));
        let pick_b = mb > ma || (mb == ma && b.se < a.se);
        return if pick_b { b.quiet() } else { a.quiet() };
    }
    if na {
        a.quiet()
    } else {
        b.quiet()
    }
}

fn special1(a: F80, env: &mut Env) -> Option<F80> {
    match a.class() {
        Class::Unsupported => {
            env.flags |= IE;
            Some(F80::INDEFINITE)
        }
        Class::SNan => {
            env.flags |= IE;
            Some(a.quiet())
        }
        Class::QNan => Some(a),
        _ => None,
    }
}

#[inline]
fn denormal_check(x: F80, env: &mut Env) {
    if x.class() == Class::Denormal {
        env.flags |= DE;
    }
}

#[inline]
fn shr_jam(x: u128, d: u32) -> u128 {
    if d == 0 {
        x
    } else if d >= 128 {
        (x != 0) as u128
    } else {
        (x >> d) | ((x & ((1u128 << d) - 1)) != 0) as u128
    }
}

/// `a + b` (or `a - b` when `sub`), rounded to `env.fmt`.
pub fn add(a: F80, b: F80, sub: bool, env: &mut Env) -> F80 {
    env.c1 = false;
    if let Some(r) = special2(a, b, env) {
        return r;
    }
    let b = if sub { b.negate() } else { b };
    denormal_check(a, env);
    denormal_check(b, env);
    let (ca, cb) = (a.class(), b.class());
    match (ca == Class::Inf, cb == Class::Inf) {
        (true, true) => {
            if a.sign() != b.sign() {
                env.flags |= IE;
                return F80::INDEFINITE;
            }
            return a;
        }
        (true, false) => return a,
        (false, true) => return b,
        _ => {}
    }
    if ca == Class::Zero && cb == Class::Zero {
        let sign = if a.sign() == b.sign() { a.sign() } else { env.rc & 3 == 1 };
        return F80::zero(sign);
    }
    if cb == Class::Zero {
        return round_value(a, env.fmt, env);
    }
    if ca == Class::Zero {
        return round_value(b, env.fmt, env);
    }
    let (sa, ea, ma) = a.unpack();
    let (sb, eb, mb) = b.unpack();
    let ((sa, ea, ma), (sb, eb, mb)) =
        if ea >= eb { ((sa, ea, ma), (sb, eb, mb)) } else { ((sb, eb, mb), (sa, ea, ma)) };
    let x = (ma as u128) << 62;
    let y = shr_jam((mb as u128) << 62, (ea - eb) as u32);
    let (sign, r) = if sa == sb {
        (sa, x + y)
    } else if x >= y {
        (sa, x - y)
    } else {
        (sb, y - x)
    };
    if r == 0 {
        return F80::zero(env.rc & 3 == 1);
    }
    finish(sign, ea - UNPACK - 62, r, env.fmt, env)
}

/// Round a value to format `f` (identity when it already fits; specials
/// pass through unchanged).
pub fn round_value(a: F80, f: Fmt, env: &mut Env) -> F80 {
    match a.class() {
        Class::Zero | Class::Inf | Class::QNan | Class::SNan | Class::Unsupported => a,
        _ => {
            let (s, e, m) = a.unpack();
            finish(s, e - UNPACK, m as u128, f, env)
        }
    }
}

/// `a * b`, rounded to `env.fmt`.
pub fn mul(a: F80, b: F80, env: &mut Env) -> F80 {
    env.c1 = false;
    if let Some(r) = special2(a, b, env) {
        return r;
    }
    denormal_check(a, env);
    denormal_check(b, env);
    let sign = a.sign() != b.sign();
    let (ca, cb) = (a.class(), b.class());
    if ca == Class::Inf || cb == Class::Inf {
        if ca == Class::Zero || cb == Class::Zero {
            env.flags |= IE;
            return F80::INDEFINITE;
        }
        return F80::inf(sign);
    }
    if ca == Class::Zero || cb == Class::Zero {
        return F80::zero(sign);
    }
    let (_, ea, ma) = a.unpack();
    let (_, eb, mb) = b.unpack();
    finish(sign, ea + eb - 2 * UNPACK, ma as u128 * mb as u128, env.fmt, env)
}

/// `a / b`, rounded to `env.fmt`.
pub fn div(a: F80, b: F80, env: &mut Env) -> F80 {
    env.c1 = false;
    if let Some(r) = special2(a, b, env) {
        return r;
    }
    let sign = a.sign() != b.sign();
    let (ca, cb) = (a.class(), b.class());
    match (ca, cb) {
        (Class::Inf, Class::Inf) | (Class::Zero, Class::Zero) => {
            env.flags |= IE;
            return F80::INDEFINITE;
        }
        (Class::Inf, _) => {
            denormal_check(b, env);
            return F80::inf(sign);
        }
        (_, Class::Inf) => {
            denormal_check(a, env);
            return F80::zero(sign);
        }
        (_, Class::Zero) => {
            denormal_check(a, env);
            env.flags |= ZE;
            return F80::inf(sign);
        }
        (Class::Zero, _) => {
            denormal_check(b, env);
            return F80::zero(sign);
        }
        _ => {}
    }
    denormal_check(a, env);
    denormal_check(b, env);
    let (_, ea, ma) = a.unpack();
    let (_, eb, mb) = b.unpack();
    let n = (ma as u128) << 64;
    let (q1, r1) = (n / mb as u128, n % mb as u128);
    let n2 = r1 << 64;
    let (q2, r2) = (n2 / mb as u128, n2 % mb as u128);
    let m = (q1 << 62) | (q2 >> 2) | ((q2 & 3 != 0 || r2 != 0) as u128);
    finish(sign, ea - eb - 126, m, env.fmt, env)
}

/// Square root, rounded to `env.fmt`.
pub fn sqrt(a: F80, env: &mut Env) -> F80 {
    env.c1 = false;
    if let Some(r) = special1(a, env) {
        return r;
    }
    match a.class() {
        Class::Zero => return a,
        Class::Inf if !a.sign() => return a,
        _ => {}
    }
    if a.sign() {
        env.flags |= IE;
        return F80::INDEFINITE;
    }
    denormal_check(a, env);
    let (_, e, m) = a.unpack();
    let mut t = m as u128;
    let mut k = e - UNPACK;
    if k & 1 != 0 {
        t <<= 1;
        k -= 1;
    }
    // Digit-by-digit square root of t * 2^72 (69 result bits).
    let (mut root, mut rem) = (0u128, 0u128);
    for i in (0..69).rev() {
        let pos = 2 * i;
        let two = if pos >= 72 { (t >> (pos - 72)) & 3 } else { 0 };
        rem = (rem << 2) | two;
        let trial = (root << 2) | 1;
        if rem >= trial {
            rem -= trial;
            root = (root << 1) | 1;
        } else {
            root <<= 1;
        }
    }
    finish(false, k / 2 - 36 - 1, (root << 1) | (rem != 0) as u128, env.fmt, env)
}

/// Partial remainder (`fprem`, or `fprem1` when `nearest`): returns the
/// remainder, the low three quotient bits and whether the reduction is
/// complete (C2 clear). The remainder is exact.
pub fn rem(a: F80, b: F80, nearest: bool, env: &mut Env) -> (F80, u8, bool) {
    env.c1 = false;
    if let Some(r) = special2(a, b, env) {
        return (r, 0, true);
    }
    let (ca, cb) = (a.class(), b.class());
    if ca == Class::Inf || cb == Class::Zero {
        env.flags |= IE;
        return (F80::INDEFINITE, 0, true);
    }
    denormal_check(a, env);
    denormal_check(b, env);
    if ca == Class::Zero || cb == Class::Inf {
        return (a, 0, true);
    }
    let (sa, ea, ma) = a.unpack();
    let (_, eb, mb) = b.unpack();
    let d = ea - eb;
    if d >= 64 {
        // Reduce the exponent difference by d - n, n in 32..=63.
        let n = 32 + (d & 31) as u32;
        let s = d - n as i32;
        let num = (ma as u128) << n;
        let q = num / mb as u128;
        let r = num % mb as u128;
        let res = finish(sa, eb + s - UNPACK, r, Fmt::ext(64), env);
        return (res, (q & 7) as u8, false);
    }
    if d < -1 || (d == -1 && !nearest) {
        return (a, 0, true);
    }
    let (num, den, e_r) =
        if d >= 0 { ((ma as u128) << d, mb as u128, eb) } else { (ma as u128, (mb as u128) << 1, eb - 1) };
    let mut q = num / den;
    let mut r = num % den;
    let mut sign = sa;
    if nearest && (2 * r > den || (2 * r == den && q & 1 != 0)) {
        q += 1;
        r = den - r;
        sign = !sa;
    }
    let res = if r == 0 { F80::zero(sa) } else { finish(sign, e_r - UNPACK, r, Fmt::ext(64), env) };
    (res, (q & 7) as u8, true)
}

/// Round to an integral value with the rounding control (`frndint`).
pub fn round_int(a: F80, env: &mut Env) -> F80 {
    env.c1 = false;
    if let Some(r) = special1(a, env) {
        return r;
    }
    match a.class() {
        Class::Zero | Class::Inf => return a,
        _ => {}
    }
    denormal_check(a, env);
    let (s, e, m) = a.unpack();
    let ue = e - BIAS;
    if ue >= 63 {
        return a;
    }
    let (q, inexact, inc) = round_to_integer(s, ue, m, env.rc);
    let r = finish(s, 0, q, Fmt::ext(64), env);
    if inexact {
        env.flags |= PE;
        env.c1 = inc;
    }
    r
}

/// Round `m * 2^(ue - 63)` (`ue < 63`) to an integer magnitude.
fn round_to_integer(sign: bool, ue: i32, m: u64, rc: u8) -> (u128, bool, bool) {
    let sh = (63 - ue as i64).min(129) as u32;
    let (q0, half, sticky) = split(m as u128, sh);
    let inc = increment(rc, sign, q0 & 1 != 0, half, sticky);
    (q0 + inc as u128, half || sticky, inc)
}

/// Convert to a signed integer of `bits` bits with rounding control `rc`.
/// `None` is an invalid conversion (the caller stores the integer indefinite).
pub fn to_int(a: F80, bits: u32, rc: u8, env: &mut Env) -> Option<i64> {
    env.c1 = false;
    match a.class() {
        Class::Unsupported | Class::QNan | Class::SNan | Class::Inf => {
            env.flags |= IE;
            return None;
        }
        Class::Zero => return Some(0),
        _ => {}
    }
    let (s, e, m) = a.unpack();
    let ue = e - BIAS;
    let lim = 1u128 << (bits - 1);
    let (q, inexact, inc) = if ue >= 63 {
        if ue >= 64 {
            env.flags |= IE;
            return None;
        }
        (m as u128, false, false)
    } else {
        round_to_integer(s, ue, m, rc)
    };
    if q > lim || (q == lim && !s) {
        env.flags |= IE;
        return None;
    }
    if inexact {
        env.flags |= PE;
        env.c1 = inc;
    }
    let v = q as i128;
    Some(if s { -v } else { v } as i64)
}

/// Exact conversion from a signed integer.
pub fn from_int(v: i64) -> F80 {
    if v == 0 {
        return F80::ZERO;
    }
    let mag = v.unsigned_abs();
    let lz = mag.leading_zeros();
    F80::new(v < 0, (BIAS + 63 - lz as i32) as u16, mag << lz)
}

/// Exact widening of a binary64 value (`fld m64`).
pub fn from_f64(bits: u64, env: &mut Env) -> F80 {
    let sign = bits >> 63 != 0;
    let e = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    widen(sign, e, frac, 52, 1023, 0x7ff, env)
}

/// Exact widening of a binary32 value (`fld m32`).
pub fn from_f32(bits: u32, env: &mut Env) -> F80 {
    let sign = bits >> 31 != 0;
    let e = ((bits >> 23) & 0xff) as i32;
    let frac = (bits & ((1u32 << 23) - 1)) as u64;
    widen(sign, e, frac, 23, 127, 0xff, env)
}

/// A binary32 memory operand of an arithmetic or compare instruction
/// (`fadd m32`, `fcom m32`, ...), widened exactly; `other` is ST(0).
pub fn operand_f32(bits: u32, other: F80, env: &mut Env) -> F80 {
    let (e, frac) = (((bits >> 23) & 0xff) as i32, (bits & ((1u32 << 23) - 1)) as u64);
    operand(bits >> 31 != 0, e, frac, 23, 127, 0xff, other, env)
}

/// A binary64 memory operand of an arithmetic or compare instruction.
pub fn operand_f64(bits: u64, other: F80, env: &mut Env) -> F80 {
    let (e, frac) = (((bits >> 52) & 0x7ff) as i32, bits & ((1u64 << 52) - 1));
    operand(bits >> 63 != 0, e, frac, 52, 1023, 0x7ff, other, env)
}

/// Unlike a load, an operand is not converted on its own: a signalling NaN
/// stays signalling, so that the operation's NaN rules apply to it (a QNaN
/// in ST(0) wins over it, and IE is raised by the operation), and a
/// denormal raises DE only when ST(0) is not a NaN, since a NaN operand
/// takes priority over the denormal-operand exception.
#[allow(clippy::too_many_arguments)]
fn operand(sign: bool, e: i32, frac: u64, fbits: u32, bias: i32, emask: i32, other: F80, env: &mut Env) -> F80 {
    if e == emask && frac != 0 {
        return F80::new(sign, 0x7fff, INT_BIT | (frac << (63 - fbits)));
    }
    let de = env.flags & DE;
    let x = widen(sign, e, frac, fbits, bias, emask, env);
    if matches!(other.class(), Class::QNan | Class::SNan | Class::Unsupported) {
        env.flags = (env.flags & !DE) | de;
    }
    x
}

fn widen(sign: bool, e: i32, frac: u64, fbits: u32, bias: i32, emask: i32, env: &mut Env) -> F80 {
    if e == emask {
        if frac == 0 {
            return F80::inf(sign);
        }
        let x = F80::new(sign, 0x7fff, INT_BIT | (frac << (63 - fbits)));
        if x.sig & QUIET == 0 {
            env.flags |= IE;
            return x.quiet();
        }
        return x;
    }
    if e == 0 {
        if frac == 0 {
            return F80::zero(sign);
        }
        env.flags |= DE;
        let lz = frac.leading_zeros();
        // value = frac * 2^(1 - bias - fbits)
        let exp = 1 - bias - fbits as i32 + 63 - lz as i32 + BIAS;
        return F80::new(sign, exp as u16, frac << lz);
    }
    F80::new(sign, (e - bias + BIAS) as u16, INT_BIT | (frac << (63 - fbits)))
}

/// Round to binary64 (`fst m64`).
pub fn to_f64(a: F80, env: &mut Env) -> u64 {
    narrow(a, Fmt::DOUBLE, 52, 1023, env)
}

/// Round to binary32 (`fst m32`).
pub fn to_f32(a: F80, env: &mut Env) -> u32 {
    narrow(a, Fmt::SINGLE, 23, 127, env) as u32
}

fn narrow(a: F80, f: Fmt, fbits: u32, bias: i32, env: &mut Env) -> u64 {
    env.c1 = false;
    env.tiny = false;
    let total = fbits + 1 + if fbits == 52 { 11 } else { 8 };
    let sign = (a.sign() as u64) << (total - 1);
    let emax_field = (2 * bias + 1) as u64;
    match a.class() {
        Class::Unsupported => {
            env.flags |= IE;
            return (1u64 << (total - 1)) | (emax_field << fbits) | (1u64 << (fbits - 1));
        }
        Class::QNan | Class::SNan => {
            if a.class() == Class::SNan {
                env.flags |= IE;
            }
            let frac = ((a.sig << 1) >> (64 - fbits)) | (1u64 << (fbits - 1));
            return sign | (emax_field << fbits) | frac;
        }
        Class::Inf => return sign | (emax_field << fbits),
        Class::Zero => return sign,
        _ => {}
    }
    let (s, e, m) = a.unpack();
    let r = round(s, e - BIAS, (m as u128) << 64, f, env);
    if r.inf {
        return sign | (emax_field << fbits);
    }
    let q = r.q;
    if q >> fbits != 0 {
        let ue = r.scale + fbits as i32;
        sign | ((((ue + bias - 1) as u64) << fbits) + q)
    } else {
        sign | q
    }
}

/// Result of an x87 comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Less,
    Equal,
    Greater,
    Unordered,
}

/// Compare `a` with `b`. `quiet` comparisons (`fucom`) raise invalid only for
/// signaling NaNs; ordered ones (`fcom`) for any NaN.
pub fn compare(a: F80, b: F80, quiet: bool, env: &mut Env) -> Cmp {
    let (ca, cb) = (a.class(), b.class());
    if ca == Class::Unsupported || cb == Class::Unsupported {
        env.flags |= IE;
        return Cmp::Unordered;
    }
    let nan = |c| matches!(c, Class::QNan | Class::SNan);
    if nan(ca) || nan(cb) {
        if !quiet || ca == Class::SNan || cb == Class::SNan {
            env.flags |= IE;
        }
        return Cmp::Unordered;
    }
    denormal_check(a, env);
    denormal_check(b, env);
    let key = |x: F80, c: Class| -> (bool, i32, u64) {
        match c {
            Class::Zero => (false, i32::MIN, 0),
            Class::Inf => (x.sign(), i32::MAX, 0),
            _ => x.unpack(),
        }
    };
    let (sa, ea, ma) = key(a, ca);
    let (sb, eb, mb) = key(b, cb);
    if ca == Class::Zero && cb == Class::Zero {
        return Cmp::Equal;
    }
    let mag = |e: i32, m: u64| ((e as i64) << 1, m);
    let neg_a = sa && ca != Class::Zero;
    let neg_b = sb && cb != Class::Zero;
    if neg_a != neg_b {
        return if neg_a { Cmp::Less } else { Cmp::Greater };
    }
    let ord = mag(ea, ma).cmp(&mag(eb, mb));
    let ord = if neg_a { ord.reverse() } else { ord };
    match ord {
        std::cmp::Ordering::Less => Cmp::Less,
        std::cmp::Ordering::Equal => Cmp::Equal,
        std::cmp::Ordering::Greater => Cmp::Greater,
    }
}

/// `a * 2^trunc(b)` (`fscale`).
pub fn scale(a: F80, b: F80, env: &mut Env) -> F80 {
    env.c1 = false;
    if let Some(r) = special2(a, b, env) {
        return r;
    }
    let (ca, cb) = (a.class(), b.class());
    if cb == Class::Inf {
        return match (ca, b.sign()) {
            (Class::Inf, true) | (Class::Zero, false) => {
                env.flags |= IE;
                F80::INDEFINITE
            }
            (Class::Inf, false) => a,
            (Class::Zero, true) => a,
            (_, false) => {
                denormal_check(a, env);
                F80::inf(a.sign())
            }
            (_, true) => {
                denormal_check(a, env);
                F80::zero(a.sign())
            }
        };
    }
    denormal_check(a, env);
    denormal_check(b, env);
    if ca == Class::Zero || ca == Class::Inf {
        return a;
    }
    let n: i64 = if cb == Class::Zero {
        0
    } else {
        let (s, e, m) = b.unpack();
        let ue = e - BIAS;
        let mag = if ue < 0 {
            0
        } else if ue >= 20 {
            1 << 20
        } else {
            (m >> (63 - ue)) as i64
        };
        if s {
            -mag
        } else {
            mag
        }
    };
    let (s, e, m) = a.unpack();
    finish(s, e - UNPACK + n as i32, m as u128, Fmt::ext(64), env)
}

/// `fxtract`: returns (exponent, significand).
pub fn xtract(a: F80, env: &mut Env) -> (F80, F80) {
    env.c1 = false;
    if let Some(r) = special1(a, env) {
        return (r, r);
    }
    match a.class() {
        Class::Zero => {
            env.flags |= ZE;
            return (F80::inf(true), a);
        }
        Class::Inf => return (F80::inf(false), a),
        _ => {}
    }
    denormal_check(a, env);
    let (s, e, m) = a.unpack();
    (from_int((e - BIAS) as i64), F80::new(s, BIAS as u16, m))
}

/// An x87 constant (`fldpi` and friends): the 64-bit significand with the
/// next 64 bits of the exact value, rounded with the rounding control. The
/// 387+ rounds these constants per RC without signaling precision.
pub fn constant(exp: u16, hi: u64, lo: u64, rc: u8) -> F80 {
    let mut env = Env::new(rc, 64);
    let m = ((hi as u128) << 64) | lo as u128;
    let r = round(false, exp as i32 - BIAS, m, Fmt::ext(64), &mut env);
    pack80(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(x: f64) -> F80 {
        from_f64(x.to_bits(), &mut Env::new(0, 64))
    }
    fn f(x: F80) -> f64 {
        f64::from_bits(to_f64(x, &mut Env::new(0, 64)))
    }

    #[test]
    fn widening_and_narrowing_round_trip() {
        for x in [1.0, -2.5, 1e300, 5e-324, 2.2250738585072014e-308, 0.1, f64::MAX, -0.0] {
            assert_eq!(f(d(x)).to_bits(), x.to_bits(), "{x}");
        }
        assert_eq!(d(1.0), F80::ONE);
        let mut e = Env::new(0, 64);
        assert_eq!(from_f32(0x0000_0001, &mut e), F80::new(false, (16383 - 149) as u16, 1 << 63));
        assert_eq!(e.flags, DE);
    }

    #[test]
    fn basic_arithmetic_matches_doubles_when_exact() {
        let mut e = Env::new(0, 64);
        assert_eq!(f(add(d(1.5), d(2.25), false, &mut e)), 3.75);
        assert_eq!(f(add(d(1.5), d(2.25), true, &mut e)), -0.75);
        assert_eq!(f(mul(d(1.5), d(-4.0), &mut e)), -6.0);
        assert_eq!(f(div(d(1.0), d(8.0), &mut e)), 0.125);
        assert_eq!(f(sqrt(d(2.25), &mut e)), 1.5);
        assert_eq!(e.flags, 0);
    }

    #[test]
    fn one_third_is_correctly_rounded_in_each_mode() {
        // 1/3 = 0.AAAA...: 64 bits of 1010..., then 1010...
        for (rc, sig, c1) in [
            (0u8, 0xaaaa_aaaa_aaaa_aaab, true),
            (1, 0xaaaa_aaaa_aaaa_aaaa, false),
            (2, 0xaaaa_aaaa_aaaa_aaab, true),
            (3, 0xaaaa_aaaa_aaaa_aaaa, false),
        ] {
            let mut e = Env::new(rc, 64);
            let r = div(F80::ONE, d(3.0), &mut e);
            assert_eq!(r, F80::new(false, 0x3ffd, sig), "rc {rc}");
            assert_eq!(e.flags, PE);
            assert_eq!(e.c1, c1);
        }
        // Precision control 53 and 24.
        let mut e = Env::new(0, 53);
        assert_eq!(f(div(F80::ONE, d(3.0), &mut e)), 1.0 / 3.0);
        let mut e = Env::new(0, 24);
        assert_eq!(f(div(F80::ONE, d(3.0), &mut e)), (1.0f32 / 3.0) as f64);
    }

    #[test]
    fn sqrt_two_is_correctly_rounded() {
        // sqrt(2) = 1.6A09E667F3BCC908 B2FB1366...
        let mut e = Env::new(0, 64);
        assert_eq!(sqrt(d(2.0), &mut e), F80::new(false, 0x3fff, 0xb504_f333_f9de_6484));
        assert_eq!(e.flags, PE);
        let mut e = Env::new(0, 64);
        assert_eq!(sqrt(d(-1.0), &mut e), F80::INDEFINITE);
        assert_eq!(e.flags, IE);
    }

    #[test]
    fn invalid_operations_and_special_values() {
        let inf = F80::inf(false);
        let mut e = Env::new(0, 64);
        assert_eq!(add(inf, inf, true, &mut e), F80::INDEFINITE);
        assert_eq!(e.flags, IE);
        let mut e = Env::new(0, 64);
        assert_eq!(mul(inf, F80::ZERO, &mut e), F80::INDEFINITE);
        let mut e = Env::new(0, 64);
        assert_eq!(div(F80::ONE, F80::ZERO.negate(), &mut e), F80::inf(true));
        assert_eq!(e.flags, ZE);
        // x - x is +0, except -0 when rounding down.
        let mut e = Env::new(0, 64);
        assert_eq!(add(d(3.0), d(3.0), true, &mut e), F80::ZERO);
        let mut e = Env::new(1, 64);
        assert_eq!(add(d(3.0), d(3.0), true, &mut e), F80::ZERO.negate());
        // Unnormal operand: invalid.
        let mut e = Env::new(0, 64);
        assert_eq!(add(F80::new(false, 0x3fff, 1), F80::ONE, false, &mut e), F80::INDEFINITE);
        assert_eq!(e.flags, IE);
    }

    #[test]
    fn nan_propagation_follows_x87_rules() {
        let qa = F80::new(false, 0x7fff, 0xc000_0000_0000_0001);
        let qb = F80::new(true, 0x7fff, 0xc000_0000_0000_0002);
        let sb = F80::new(false, 0x7fff, 0x8000_0000_0000_0005);
        let mut e = Env::new(0, 64);
        assert_eq!(add(qa, qb, false, &mut e), qb);
        assert_eq!(e.flags, 0);
        // QNaN beats SNaN regardless of significand; invalid raised.
        assert_eq!(add(qa, sb, false, &mut e), qa);
        assert_eq!(e.flags, IE);
        let mut e = Env::new(0, 64);
        assert_eq!(mul(sb, F80::ONE, &mut e), sb.quiet());
        assert_eq!(e.flags, IE);
        // fsub with a NaN operand does not flip the NaN's sign.
        let mut e = Env::new(0, 64);
        assert_eq!(add(F80::ONE, qa, true, &mut e), qa);
    }

    #[test]
    fn overflow_underflow_and_tininess_after_rounding() {
        let max = F80::new(false, 0x7ffe, u64::MAX);
        let mut e = Env::new(0, 64);
        assert_eq!(mul(max, d(2.0), &mut e), F80::inf(false));
        assert_eq!(e.flags, OE | PE);
        let mut e = Env::new(3, 64);
        assert_eq!(mul(max, d(2.0), &mut e), max);
        assert_eq!(e.flags, OE | PE);
        // Smallest normal / 2: exact denormal, no underflow flag (masked).
        let min = F80::new(false, 1, 1 << 63);
        let mut e = Env::new(0, 64);
        assert_eq!(div(min, d(2.0), &mut e), F80::new(false, 0, 1 << 62));
        assert_eq!(e.flags, 0);
        assert!(e.tiny);
        // Denormal true minimum / 2: rounds to zero (ties to even), UE|PE.
        let tmin = F80::new(false, 0, 1);
        let mut e = Env::new(0, 64);
        assert_eq!(div(tmin, d(2.0), &mut e), F80::ZERO);
        assert_eq!(e.flags, DE | UE | PE);
        // Rounds up to the smallest normal: not tiny after rounding.
        let just_below = F80::new(false, 0, (1 << 63) - 1);
        let mut e = Env::new(2, 64);
        let r = mul(just_below, F80::new(false, 0x3fff, (1 << 63) | 1), &mut e);
        assert_eq!(r, min);
        assert_eq!(e.flags & UE, 0);
        assert_ne!(e.flags & PE, 0);
    }

    #[test]
    fn integer_conversions() {
        let mut e = Env::new(0, 64);
        assert_eq!(to_int(d(2.5), 32, 0, &mut e), Some(2));
        assert_eq!(to_int(d(3.5), 32, 0, &mut e), Some(4));
        assert_eq!(to_int(d(-2.5), 32, 1, &mut e), Some(-3));
        assert_eq!(to_int(d(-2.5), 32, 3, &mut e), Some(-2));
        assert_eq!(to_int(d(2147483648.0), 32, 0, &mut e), None);
        assert_eq!(to_int(d(-2147483648.0), 32, 0, &mut e), Some(-2147483648));
        assert_eq!(to_int(d(-9.223_372_036_854_776e18), 64, 0, &mut e), Some(i64::MIN));
        assert_eq!(to_int(d(9.223_372_036_854_776e18), 64, 0, &mut e), None);
        assert_eq!(to_int(d(32767.4), 16, 0, &mut e), Some(32767));
        assert_eq!(to_int(d(32767.5), 16, 0, &mut e), None);
        for v in [0i64, 1, -1, i64::MIN, i64::MAX, 12345678901234] {
            assert_eq!(to_int(from_int(v), 64, 0, &mut e), Some(v));
        }
    }

    #[test]
    fn round_to_integer_and_remainder() {
        let mut e = Env::new(0, 64);
        assert_eq!(f(round_int(d(2.5), &mut e)), 2.0);
        assert_eq!(f(round_int(d(-0.4), &mut e)).to_bits(), (-0.0f64).to_bits());
        let mut e = Env::new(2, 64);
        assert_eq!(f(round_int(d(0.1), &mut e)), 1.0);
        assert!(e.c1);
        let mut e = Env::new(0, 64);
        let (r, q, done) = rem(d(7.0), d(2.0), false, &mut e);
        assert_eq!((f(r), q, done), (1.0, 3, true));
        let (r, q, done) = rem(d(7.0), d(2.0), true, &mut e);
        assert_eq!((f(r), q, done), (-1.0, 4, true));
        let (r, _, _) = rem(d(-7.5), d(2.0), false, &mut e);
        assert_eq!(f(r), -1.5);
        let (r, _, done) = rem(d(1e300), d(3.0), false, &mut e);
        assert!(!done);
        assert!(f(r) < 1e300);
        assert_eq!(e.flags, 0);
    }

    #[test]
    fn constants_round_with_rc() {
        // pi = C90FDAA2 2168C234 C4C6628B...
        let pi = |rc| constant(0x4000, 0xc90f_daa2_2168_c234, 0xc4c6_628b_80dc_1cd1, rc);
        assert_eq!(pi(0).sig, 0xc90f_daa2_2168_c235);
        assert_eq!(pi(1).sig, 0xc90f_daa2_2168_c234);
        assert_eq!(pi(2).sig, 0xc90f_daa2_2168_c235);
        assert_eq!(pi(3).sig, 0xc90f_daa2_2168_c234);
    }

    #[test]
    fn compare_orders_values() {
        let mut e = Env::new(0, 64);
        assert_eq!(compare(d(1.0), d(2.0), false, &mut e), Cmp::Less);
        assert_eq!(compare(d(-1.0), d(-2.0), false, &mut e), Cmp::Greater);
        assert_eq!(compare(F80::ZERO, F80::ZERO.negate(), false, &mut e), Cmp::Equal);
        assert_eq!(compare(F80::inf(true), d(-1e300), false, &mut e), Cmp::Less);
        assert_eq!(e.flags, 0);
        assert_eq!(compare(F80::INDEFINITE, d(1.0), true, &mut e), Cmp::Unordered);
        assert_eq!(e.flags, 0);
        assert_eq!(compare(F80::INDEFINITE, d(1.0), false, &mut e), Cmp::Unordered);
        assert_eq!(e.flags, IE);
    }

    /// Check `vectors` (lines `op rc prec a b result flags c1`, produced by an
    /// independent exact-rational oracle) and return the mismatches.
    fn check_vectors(vectors: &str) -> Vec<String> {
        let hex = |t: &str| F80 {
            se: u16::from_str_radix(&t[..4], 16).unwrap(),
            sig: u64::from_str_radix(&t[4..], 16).unwrap(),
        };
        let mut bad = Vec::new();
        for line in vectors.lines().filter(|l| !l.is_empty()) {
            let t: Vec<&str> = line.split_whitespace().collect();
            let (rc, prec) = (t[1].parse::<u8>().unwrap(), t[2].parse::<u32>().unwrap());
            let (a, b, want) = (hex(t[3]), hex(t[4]), hex(t[5]));
            let (wflags, wc1) = (u16::from_str_radix(t[6], 16).unwrap(), t[7] == "1");
            let mut e = Env::new(rc, prec);
            let r = match t[0] {
                "a" => add(a, b, false, &mut e),
                "s" => add(a, b, true, &mut e),
                "m" => mul(a, b, &mut e),
                "d" => div(a, b, &mut e),
                _ => sqrt(a, &mut e),
            };
            let c1 = e.flags & PE != 0 && e.c1;
            if r != want || e.flags != wflags || c1 != wc1 {
                bad.push(format!("{line} -> {:04x}{:016x} {:02x} {}", r.se, r.sig, e.flags, c1 as u8));
            }
        }
        bad
    }

    #[test]
    fn matches_exact_rational_oracle() {
        let bad = check_vectors(include_str!("f80_vectors.txt"));
        assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
    }

    #[test]
    #[ignore]
    fn matches_oracle_file_from_env() {
        let path = std::env::var("SIMPIPE_F80_VECTORS").expect("SIMPIPE_F80_VECTORS");
        let bad = check_vectors(&std::fs::read_to_string(path).unwrap());
        assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
    }
}
