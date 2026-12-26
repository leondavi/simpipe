//! Built-in CPU custom units (`builtin:<kind>`).
//!
//! * `builtin:mac_array` (params `m=4, n=4, k=16, dtype="i8"|"f32",
//!   macs_per_cycle=64`): function 0 `mma` computes `C += A x B` with the
//!   `m x k` matrix A at `rs1` (row stride `arg0`), the `k x n` matrix B at
//!   `rs2` (row stride `arg1`) and the `m x n` matrix C at `arg2` (row
//!   stride `arg3`); with `dtype = "i8"` A and B are int8 and C int32, with
//!   `"f32"` all three are float32. A stride of 0 means dense rows. Latency
//!   `latency + ceil(m*n*k / macs_per_cycle)`; the array is busy for the
//!   `ceil(m*n*k / macs_per_cycle)` passes. Function 1 `zero` clears the
//!   C matrix at `rs1` (row stride `rs2`).
//! * `builtin:dot` (params `dtype="i32"|"f32"|"f64", lanes=8`): function 0
//!   returns the dot product of the `arg0`-element vectors at `rs1` and `rs2`
//!   (integers summed as wrapping 64-bit values; a float result as its bits).
//!   Latency `latency + ceil(len / lanes)`; the lanes are busy for the
//!   `ceil(len / lanes)` passes.
//!
//! A pipelined unit (or one with an `interval`) thus accepts the next call
//! `max(passes, interval)` cycles after one, so it never exceeds its
//! declared rate; a non-pipelined unit is busy for the whole latency, as
//! any other. Elements are little-endian. Float sums run in element order.

use serde_json::Value;

use super::{CustomUnit, CustomUnitImpl, CxCall, CxReply, UnitMemory};
use crate::types::{SimError, SimResult};

/// The built-in unit kinds.
pub const KINDS: &[&str] = &["mac_array", "dot"];

/// Most elements of one `dot` call (a guard against runaway lengths).
const MAX_DOT_LEN: u64 = 1 << 24;

/// Most bytes of one `mac_array` operand.
const MAX_MATRIX_BYTES: u64 = 1 << 24;

pub fn unit(u: &CustomUnit, _core: u32) -> SimResult<Box<dyn CustomUnitImpl>> {
    let kind = u.impl_.strip_prefix("builtin:").unwrap_or(&u.impl_);
    match kind {
        "mac_array" => Ok(Box::new(MacArray::new(u)?)),
        "dot" => Ok(Box::new(Dot::new(u)?)),
        _ => Err(SimError::Config(format!(
            "custom.units `{}`: unknown built-in unit `{kind}` (built-in: {})",
            u.name,
            KINDS.join(", ")
        ))),
    }
}

/// The occupancy of a call that keeps the unit's compute busy for `passes`
/// cycles, given the unit's `(pipelined, interval)`: `max(passes,
/// interval)` for a pipelined unit or one with an issue interval; `None`
/// (the whole latency, which covers the passes) for a non-pipelined one.
fn busy(rate: (bool, u32), passes: u64) -> Option<u32> {
    let (pipelined, interval) = rate;
    (pipelined || interval > 0).then(|| (passes.min(u32::MAX as u64) as u32).max(interval).max(1))
}

/// Check the params of unit `u` against `known` and read them.
struct Params<'a> {
    u: &'a CustomUnit,
}

impl<'a> Params<'a> {
    fn new(u: &'a CustomUnit, known: &[&str]) -> SimResult<Self> {
        for k in u.params.keys() {
            if !known.contains(&k.as_str()) {
                return Err(SimError::Config(format!(
                    "custom.units `{}` ({}): unknown param `{k}` (params: {})",
                    u.name,
                    u.impl_,
                    known.join(", ")
                )));
            }
        }
        Ok(Params { u })
    }

    fn int(&self, key: &str, default: u64, min: u64, max: u64) -> SimResult<u64> {
        match self.u.params.get(key) {
            None => Ok(default),
            Some(v) => match v.as_u64() {
                Some(n) if (min..=max).contains(&n) => Ok(n),
                _ => Err(SimError::Config(format!(
                    "custom.units `{}` ({}): param `{key}` must be an integer in {min}..={max} (got {v})",
                    self.u.name, self.u.impl_
                ))),
            },
        }
    }

    fn choice(&self, key: &str, default: &'static str, choices: &[&'static str]) -> SimResult<&'static str> {
        match self.u.params.get(key) {
            None => Ok(default),
            Some(Value::String(s)) if choices.contains(&s.as_str()) => {
                Ok(choices.iter().copied().find(|c| c == s).expect("checked"))
            }
            Some(v) => Err(SimError::Config(format!(
                "custom.units `{}` ({}): param `{key}` must be one of {} (got {v})",
                self.u.name,
                self.u.impl_,
                choices.join(", ")
            ))),
        }
    }
}

/// Read `rows` rows of `row_bytes` bytes at `addr`, `stride` bytes apart.
fn gather(
    mem: &mut dyn UnitMemory,
    addr: u64,
    rows: usize,
    row_bytes: usize,
    stride: u64,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    out.resize(rows * row_bytes, 0);
    for r in 0..rows {
        let a = addr.wrapping_add(r as u64 * stride);
        mem.read(a, &mut out[r * row_bytes..(r + 1) * row_bytes]).map_err(fault)?;
    }
    Ok(())
}

fn scatter(
    mem: &mut dyn UnitMemory,
    addr: u64,
    rows: usize,
    row_bytes: usize,
    stride: u64,
    data: &[u8],
) -> Result<(), String> {
    for r in 0..rows {
        let a = addr.wrapping_add(r as u64 * stride);
        mem.write(a, &data[r * row_bytes..(r + 1) * row_bytes]).map_err(fault)?;
    }
    Ok(())
}

fn fault(addr: u64) -> String {
    format!("memory fault at 0x{addr:x}")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MacType {
    I8,
    F32,
}

struct MacArray {
    m: usize,
    n: usize,
    k: usize,
    ty: MacType,
    latency: u32,
    busy: Option<u32>,
    a: Vec<u8>,
    b: Vec<u8>,
    c: Vec<u8>,
}

impl MacArray {
    fn new(u: &CustomUnit) -> SimResult<Self> {
        let p = Params::new(u, &["m", "n", "k", "dtype", "macs_per_cycle"])?;
        let m = p.int("m", 4, 1, 256)? as usize;
        let n = p.int("n", 4, 1, 256)? as usize;
        let k = p.int("k", 16, 1, 1024)? as usize;
        let ty = match p.choice("dtype", "i8", &["i8", "f32"])? {
            "i8" => MacType::I8,
            _ => MacType::F32,
        };
        let macs = p.int("macs_per_cycle", 64, 1, 1 << 20)?;
        let extra = ((m * n * k) as u64).div_ceil(macs);
        Ok(MacArray {
            m,
            n,
            k,
            ty,
            latency: u.latency.saturating_add(extra.min(u32::MAX as u64) as u32),
            busy: busy((u.pipelined, u.interval), extra),
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
        })
    }

    fn in_bytes(&self) -> usize {
        if self.ty == MacType::I8 {
            1
        } else {
            4
        }
    }

    fn mma(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        let (m, n, k, e) = (self.m, self.n, self.k, self.in_bytes());
        let dense = |s: u64, row: usize| if s == 0 { row as u64 } else { s };
        let (sa, sb, sc) = (dense(c.args[0], k * e), dense(c.args[1], n * e), dense(c.args[3], n * 4));
        for (what, s) in [("A", sa), ("B", sb), ("C", sc)] {
            if s > MAX_MATRIX_BYTES {
                return Err(format!("mma: row stride of {what} is {s} bytes (at most {MAX_MATRIX_BYTES})"));
            }
        }
        gather(mem, c.rs1, m, k * e, sa, &mut self.a)?;
        gather(mem, c.rs2, k, n * e, sb, &mut self.b)?;
        gather(mem, c.args[2], m, n * 4, sc, &mut self.c)?;
        match self.ty {
            MacType::I8 => {
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0i32;
                        for kk in 0..k {
                            let a = self.a[i * k + kk] as i8 as i32;
                            let b = self.b[kk * n + j] as i8 as i32;
                            acc = acc.wrapping_add(a.wrapping_mul(b));
                        }
                        let o = (i * n + j) * 4;
                        let old = i32::from_le_bytes(self.c[o..o + 4].try_into().expect("4 bytes"));
                        self.c[o..o + 4].copy_from_slice(&old.wrapping_add(acc).to_le_bytes());
                    }
                }
            }
            MacType::F32 => {
                let f = |v: &[u8], idx: usize| f32::from_le_bytes(v[idx * 4..idx * 4 + 4].try_into().expect("4 bytes"));
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0f32;
                        for kk in 0..k {
                            acc += f(&self.a, i * k + kk) * f(&self.b, kk * n + j);
                        }
                        let o = i * n + j;
                        let v = f(&self.c, o) + acc;
                        self.c[o * 4..o * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        scatter(mem, c.args[2], m, n * 4, sc, &self.c)?;
        Ok(CxReply { latency: Some(self.latency), busy: self.busy, ..Default::default() })
    }

    fn zero(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        let row = self.n * 4;
        let stride = if c.rs2 == 0 { row as u64 } else { c.rs2 };
        if stride > MAX_MATRIX_BYTES {
            return Err(format!("zero: row stride is {stride} bytes (at most {MAX_MATRIX_BYTES})"));
        }
        self.c.clear();
        self.c.resize(self.m * row, 0);
        scatter(mem, c.rs1, self.m, row, stride, &self.c)?;
        Ok(CxReply::default())
    }
}

impl CustomUnitImpl for MacArray {
    fn call(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        match c.func {
            0 => self.mma(c, mem),
            1 => self.zero(c, mem),
            f => Err(format!("mac_array has no function {f} (0 = mma, 1 = zero)")),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DotType {
    I32,
    F32,
    F64,
}

struct Dot {
    ty: DotType,
    lanes: u64,
    latency: u32,
    /// The unit's `pipelined` and `interval`.
    rate: (bool, u32),
    a: Vec<u8>,
    b: Vec<u8>,
}

impl Dot {
    fn new(u: &CustomUnit) -> SimResult<Self> {
        let p = Params::new(u, &["dtype", "lanes"])?;
        let ty = match p.choice("dtype", "i32", &["i32", "f32", "f64"])? {
            "i32" => DotType::I32,
            "f32" => DotType::F32,
            _ => DotType::F64,
        };
        let lanes = p.int("lanes", 8, 1, 1 << 16)?;
        Ok(Dot { ty, lanes, latency: u.latency, rate: (u.pipelined, u.interval), a: Vec::new(), b: Vec::new() })
    }
}

impl CustomUnitImpl for Dot {
    fn call(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        if c.func != 0 {
            return Err(format!("dot has no function {} (0 = dot)", c.func));
        }
        let len = c.args[0];
        if len > MAX_DOT_LEN {
            return Err(format!("dot: length {len} is more than {MAX_DOT_LEN} elements"));
        }
        let e = if self.ty == DotType::F64 { 8 } else { 4 };
        let bytes = len as usize * e;
        gather(mem, c.rs1, 1, bytes, 0, &mut self.a)?;
        gather(mem, c.rs2, 1, bytes, 0, &mut self.b)?;
        let (a, b) = (&self.a, &self.b);
        let rd = match self.ty {
            DotType::I32 => {
                let v =
                    |x: &[u8], i: usize| i32::from_le_bytes(x[i * 4..i * 4 + 4].try_into().expect("4 bytes")) as i64;
                (0..len as usize).fold(0i64, |s, i| s.wrapping_add(v(a, i).wrapping_mul(v(b, i)))) as u64
            }
            DotType::F32 => {
                let v = |x: &[u8], i: usize| f32::from_le_bytes(x[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
                (0..len as usize).fold(0f32, |s, i| s + v(a, i) * v(b, i)).to_bits() as u64
            }
            DotType::F64 => {
                let v = |x: &[u8], i: usize| f64::from_le_bytes(x[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
                (0..len as usize).fold(0f64, |s, i| s + v(a, i) * v(b, i)).to_bits()
            }
        };
        let passes = len.div_ceil(self.lanes);
        let extra = passes.min(u32::MAX as u64) as u32;
        Ok(CxReply {
            rd,
            latency: Some(self.latency.saturating_add(extra)),
            busy: busy(self.rate, passes),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Flat(Vec<u8>);
    impl UnitMemory for Flat {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
            let a = addr as usize;
            let s = self.0.get(a..a + out.len()).ok_or(addr)?;
            out.copy_from_slice(s);
            Ok(())
        }
        fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
            let a = addr as usize;
            self.0.get_mut(a..a + data.len()).ok_or(addr)?.copy_from_slice(data);
            Ok(())
        }
    }

    fn cfg(kind: &str, params: Value) -> CustomUnit {
        CustomUnit {
            name: "u".into(),
            impl_: format!("builtin:{kind}"),
            params: params.as_object().cloned().unwrap_or_default(),
            latency: 4,
            ..Default::default()
        }
    }

    fn call(func: u8, rs1: u64, rs2: u64, args: [u64; 8]) -> CxCall {
        CxCall { func, rs1, rs2, args, core: 0, hart: 0, pc: 0, seq: 0 }
    }

    #[test]
    fn mac_array_i8_matches_a_reference_with_strides() {
        let (m, n, k) = (3usize, 2usize, 5usize);
        let mut u =
            unit(&cfg("mac_array", serde_json::json!({"m": 3, "n": 2, "k": 5, "macs_per_cycle": 4})), 0).unwrap();
        let mut mem = Flat(vec![0; 4096]);
        let (pa, pb, pc) = (0x100u64, 0x400u64, 0x800u64);
        let (sa, sb, sc) = (16u64, 8u64, 32u64);
        let a = |i: usize, kk: usize| ((i * 7 + kk * 3) as i32 - 9) as i8;
        let b = |kk: usize, j: usize| ((kk * 5 + j * 11) as i32 - 20) as i8;
        for i in 0..m {
            for kk in 0..k {
                mem.0[(pa + i as u64 * sa) as usize + kk] = a(i, kk) as u8;
            }
        }
        for kk in 0..k {
            for j in 0..n {
                mem.0[(pb + kk as u64 * sb) as usize + j] = b(kk, j) as u8;
            }
        }
        for i in 0..m {
            for j in 0..n {
                let o = (pc + i as u64 * sc) as usize + j * 4;
                mem.0[o..o + 4].copy_from_slice(&(100 * i as i32 + j as i32).to_le_bytes());
            }
        }
        let r = u.call(&call(0, pa, pb, [sa, sb, pc, sc, 0, 0, 0, 0]), &mut mem).unwrap();
        assert_eq!(r.latency, Some(4 + 30u32.div_ceil(4)));
        // The array is busy for its passes: at most `macs_per_cycle` MACs a cycle.
        assert_eq!(r.busy, Some(30u32.div_ceil(4)));
        for i in 0..m {
            for j in 0..n {
                let want = 100 * i as i32 + j as i32 + (0..k).map(|kk| a(i, kk) as i32 * b(kk, j) as i32).sum::<i32>();
                let o = (pc + i as u64 * sc) as usize + j * 4;
                assert_eq!(i32::from_le_bytes(mem.0[o..o + 4].try_into().unwrap()), want, "C[{i}][{j}]");
            }
        }
        // zero clears exactly the matrix.
        u.call(&call(1, pc, sc, [0; 8]), &mut mem).unwrap();
        for i in 0..m {
            let o = (pc + i as u64 * sc) as usize;
            assert!(mem.0[o..o + 8].iter().all(|&b| b == 0));
        }
        assert!(u.call(&call(2, 0, 0, [0; 8]), &mut mem).unwrap_err().contains("no function 2"));
        // A fault is reported, not ignored.
        assert!(u.call(&call(0, 1 << 20, pb, [0; 8]), &mut mem).unwrap_err().contains("memory fault"));
    }

    #[test]
    fn occupancy_is_the_passes_unless_the_unit_is_not_pipelined() {
        let mut mem = Flat(vec![0; 4096]);
        let with = |kind: &str, params: Value, pipelined: bool, interval: u32| {
            let mut c = cfg(kind, params);
            (c.pipelined, c.interval) = (pipelined, interval);
            unit(&c, 0).unwrap()
        };
        let mac = serde_json::json!({"m": 4, "n": 4, "k": 16, "macs_per_cycle": 64});
        let dot = serde_json::json!({"dtype": "i32", "lanes": 8});
        let mma = call(0, 0x100, 0x200, [0, 0, 0x400, 0, 0, 0, 0, 0]);
        let dot64 = call(0, 0x100, 0x400, [64, 0, 0, 0, 0, 0, 0, 0]);
        for (pipelined, interval, mac_busy, dot_busy) in [
            (true, 0, Some(4), Some(8)),
            (true, 6, Some(6), Some(8)),
            (false, 0, None, None),
            (false, 9, Some(9), Some(9)),
        ] {
            let r = with("mac_array", mac.clone(), pipelined, interval).call(&mma, &mut mem).unwrap();
            assert_eq!(r.busy, mac_busy, "mac_array pipelined={pipelined} interval={interval}");
            let r = with("dot", dot.clone(), pipelined, interval).call(&dot64, &mut mem).unwrap();
            assert_eq!(r.busy, dot_busy, "dot pipelined={pipelined} interval={interval}");
        }
        // An empty dot still takes the unit for a cycle.
        let r = with("dot", dot, true, 0).call(&call(0, 0, 0, [0; 8]), &mut mem).unwrap();
        assert_eq!(r.busy, Some(1));
    }

    #[test]
    fn mac_array_f32_and_dot() {
        let mut u = unit(&cfg("mac_array", serde_json::json!({"m": 1, "n": 1, "k": 3, "dtype": "f32"})), 0).unwrap();
        let mut mem = Flat(vec![0; 256]);
        for (i, v) in [1.5f32, 2.0, -1.0].iter().enumerate() {
            mem.0[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [2.0f32, 0.25, 4.0].iter().enumerate() {
            mem.0[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        mem.0[128..132].copy_from_slice(&10f32.to_le_bytes());
        // B is 3 x 1: rows of 4 bytes, dense.
        u.call(&call(0, 0, 64, [0, 0, 128, 0, 0, 0, 0, 0]), &mut mem).unwrap();
        assert_eq!(f32::from_le_bytes(mem.0[128..132].try_into().unwrap()), 10.0 + 3.0 + 0.5 - 4.0);

        let mut d = unit(&cfg("dot", serde_json::json!({"dtype": "i32", "lanes": 2})), 0).unwrap();
        for (i, v) in [3i32, -4, 5].iter().enumerate() {
            mem.0[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            mem.0[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&(v * 2).to_le_bytes());
        }
        let r = d.call(&call(0, 0, 64, [3, 0, 0, 0, 0, 0, 0, 0]), &mut mem).unwrap();
        assert_eq!(r.rd as i64, 2 * (9 + 16 + 25));
        assert_eq!(r.latency, Some(4 + 2));
        let mut d = unit(&cfg("dot", serde_json::json!({"dtype": "f64"})), 0).unwrap();
        mem.0[..8].copy_from_slice(&1.5f64.to_le_bytes());
        mem.0[64..72].copy_from_slice(&(-2.0f64).to_le_bytes());
        assert_eq!(f64::from_bits(d.call(&call(0, 0, 64, [1, 0, 0, 0, 0, 0, 0, 0]), &mut mem).unwrap().rd), -3.0);
    }

    #[test]
    fn bad_params_are_named() {
        let e = |p| unit(&cfg("mac_array", p), 0).err().unwrap().to_string();
        assert!(e(serde_json::json!({"mm": 4})).contains("unknown param `mm`"));
        assert!(e(serde_json::json!({"m": 0})).contains("`m` must be an integer"));
        assert!(e(serde_json::json!({"dtype": "i4"})).contains("one of i8, f32"));
        assert!(unit(&cfg("fft", serde_json::json!({})), 0).err().unwrap().to_string().contains("unknown built-in"));
    }
}
