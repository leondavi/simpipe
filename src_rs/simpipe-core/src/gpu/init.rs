//! Initial contents of GPU buffers and scalar kernel parameters, as the
//! command line (`simpipe gpu --buffer TYPE:COUNT:INIT --scalar V`), the
//! desktop app and launch plans give them: one parser and one generator, so
//! the same launch gets the same inputs everywhere.
//!
//! **Generator.** Every initializer draws from one xorshift32 stream that
//! starts at [`SEED`] and advances once per element, whatever the
//! initializer (`rand` uses the draws; the others only advance it). The
//! command line and the app take a launch's buffers from one stream, in
//! parameter order: buffer `k` continues where buffer `k - 1` ended. A
//! launch plan starts the stream anew for each buffer, from the buffer's
//! `seed` (default [`SEED`]). `rand` gives `f32` values in `[0, 1)` in steps
//! of 1/10000 and integers in `0..1000`.

use super::plan::Elem;

/// The start of the stream.
pub const SEED: u32 = 0x1234_5678;

/// What a buffer is filled with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    Zero,
    /// The element's index (`0.0, 1.0, ...` for `f32`).
    Iota,
    Ones,
    /// Draws of the stream (see the module documentation).
    Rand,
    /// One raw 32-bit value in every element.
    Value(u32),
}

impl Init {
    /// Parse an initializer for elements of type `elem`: `zero`, `iota`,
    /// `ones`, `rand` (any case) or a number (see [`parse_value`]).
    pub fn parse(elem: Elem, s: &str) -> Result<Init, String> {
        let t = s.trim();
        Ok(match t.to_ascii_lowercase().as_str() {
            "zero" => Init::Zero,
            "iota" => Init::Iota,
            "ones" => Init::Ones,
            "rand" => Init::Rand,
            _ => {
                Init::Value(parse_value(elem, t).map_err(|_| {
                    format!("bad {} initializer `{t}` (zero, iota, ones, rand or a number)", elem.name())
                })?)
            }
        })
    }
}

/// A number as a raw element of type `elem`: an `f32` for `f32` buffers;
/// for integer buffers an integer (decimal, negative or `0x` hex) in
/// `i32::MIN..=u32::MAX`, stored in two's complement.
pub fn parse_value(elem: Elem, s: &str) -> Result<u32, String> {
    let t = s.trim();
    let bad = || format!("bad {} value `{t}`", elem.name());
    match elem {
        Elem::F32 => t.trim_end_matches(['f', 'F']).parse::<f32>().map(f32::to_bits).map_err(|_| bad()),
        _ => parse_int(t).ok_or_else(bad),
    }
}

/// An integer in `i32::MIN..=u32::MAX` (decimal, negative or `0x` hex) as
/// 32 bits.
fn parse_int(t: &str) -> Option<u32> {
    let (neg, digits) = match t.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let v = match digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        Some(h) => i64::from_str_radix(h, 16).ok()?,
        None => digits.parse::<i64>().ok()?,
    };
    let v = if neg { -v } else { v };
    (i32::MIN as i64..=u32::MAX as i64).contains(&v).then_some(v as u32)
}

/// A scalar kernel parameter as 32 bits: an integer (decimal, negative or
/// `0x` hex, in `i32::MIN..=u32::MAX`), or an `f32` when it has a decimal
/// point, an exponent or an `f` suffix (`2.5`, `1e-3`, `2.0f`, `-inf`,
/// `nan`).
pub fn parse_scalar(s: &str) -> Result<u32, String> {
    let t = s.trim();
    if let Some(v) = parse_int(t) {
        return Ok(v);
    }
    // An integer out of range is an error, not a float.
    let integer = t.trim_start_matches(['-', '+']);
    let hex = integer.starts_with("0x");
    let digits = !integer.is_empty() && integer.bytes().all(|b| b.is_ascii_digit());
    if !hex && !digits {
        if let Ok(f) = t.trim_end_matches(['f', 'F']).parse::<f32>() {
            return Ok(f.to_bits());
        }
    }
    Err(format!(
        "bad scalar `{t}` (an integer such as 42, -1 or 0x10 in -2^31..2^32-1, or a float such as 2.5, 1e-3 or 2.0f)"
    ))
}

/// The xorshift32 stream initializers draw from.
#[derive(Clone, Debug)]
pub struct Stream(u32);

impl Default for Stream {
    fn default() -> Self {
        Stream(SEED)
    }
}

impl Stream {
    /// A stream starting at `seed` (a plan buffer's `seed`; 0 would stay
    /// 0, so the low bit is set).
    pub fn new(seed: u32) -> Stream {
        Stream(seed | 1)
    }

    /// Fill `out` with elements `first..first + out.len()` of a buffer of
    /// type `elem` initialized with `init`, advancing the stream once per
    /// element.
    pub fn fill(&mut self, elem: Elem, init: Init, first: usize, out: &mut [u32]) {
        let mut r = self.0;
        for (k, o) in out.iter_mut().enumerate() {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            let i = first + k;
            *o = match (init, elem) {
                (Init::Zero, _) => 0,
                (Init::Iota, Elem::F32) => (i as f32).to_bits(),
                (Init::Iota, _) => i as u32,
                (Init::Ones, Elem::F32) => 1.0f32.to_bits(),
                (Init::Ones, _) => 1,
                (Init::Rand, Elem::F32) => ((r % 10000) as f32 / 10000.0).to_bits(),
                (Init::Rand, _) => r % 1000,
                (Init::Value(v), _) => v,
            };
        }
        self.0 = r;
    }

    /// The next `n` elements as a vector (see [`Stream::fill`]).
    pub fn take(&mut self, elem: Elem, init: Init, n: usize) -> Vec<u32> {
        let mut v = vec![0u32; n];
        self.fill(elem, init, 0, &mut v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initializers_parse_like_every_front_end_did() {
        assert_eq!(Init::parse(Elem::F32, "RAND"), Ok(Init::Rand));
        assert_eq!(Init::parse(Elem::U32, " iota "), Ok(Init::Iota));
        assert_eq!(Init::parse(Elem::I32, "-7"), Ok(Init::Value(-7i32 as u32)));
        assert_eq!(Init::parse(Elem::U32, "4294967295"), Ok(Init::Value(u32::MAX)));
        assert_eq!(Init::parse(Elem::U32, "0x10"), Ok(Init::Value(16)));
        assert_eq!(Init::parse(Elem::F32, "2.5"), Ok(Init::Value(2.5f32.to_bits())));
        assert_eq!(Init::parse(Elem::F32, "3"), Ok(Init::Value(3.0f32.to_bits())));
        assert!(Init::parse(Elem::U32, "abc").is_err());
        assert!(Init::parse(Elem::U32, "2.5").is_err());
        assert!(Init::parse(Elem::I32, "4294967296").is_err());
    }

    #[test]
    fn scalars_take_integers_hex_and_floats() {
        assert_eq!(parse_scalar("42"), Ok(42));
        assert_eq!(parse_scalar("-1"), Ok(u32::MAX));
        assert_eq!(parse_scalar("0x10"), Ok(16));
        assert_eq!(parse_scalar("0xe"), Ok(14));
        assert_eq!(parse_scalar("2.5"), Ok(2.5f32.to_bits()));
        assert_eq!(parse_scalar("1e-3"), Ok(1e-3f32.to_bits()));
        assert_eq!(parse_scalar("2.0f"), Ok(2.0f32.to_bits()));
        assert_eq!(parse_scalar("-0.5"), Ok((-0.5f32).to_bits()));
        assert_eq!(parse_scalar("4294967295"), Ok(u32::MAX));
        for bad in ["nope", "", "0xZZ", "4294967296", "-2147483649", "0x1.5"] {
            assert!(parse_scalar(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_stream_does_not_depend_on_the_chunks() {
        let whole = Stream::default().take(Elem::F32, Init::Rand, 1000);
        let mut s = Stream::default();
        let mut parts = vec![0u32; 1000];
        for (k, c) in parts.chunks_mut(37).enumerate() {
            s.fill(Elem::F32, Init::Rand, k * 37, c);
        }
        assert_eq!(parts, whole);
        // The first values of the canonical stream (documented results use them).
        let v = Stream::default().take(Elem::U32, Init::Rand, 3);
        let mut r = SEED;
        let want: Vec<u32> = (0..3)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 17;
                r ^= r << 5;
                r % 1000
            })
            .collect();
        assert_eq!(v, want);
    }
}
