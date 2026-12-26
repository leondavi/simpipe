//! Built-in GPU custom units (`builtin:<kind>` in `custom_units[i].impl`).
//!
//! * `builtin:tile_mma`: an SG-wide tile multiply-accumulate, `D = A x B +
//!   C`, with exactly the semantics, fragment layout and rounding of `tmac`
//!   (it runs `matrix::execute`), so it is the bit-exact reference for
//!   custom matrix engines. Params: `m`, `n`, `k` (8x8x8 or 16x16x16,
//!   default 16), `input` (`f16`, `bf16`, `s8` (also `i8`) or `u8`; default `f16`;
//!   accumulation in f32 or s32) and `macs_per_cycle` (default 0: the unit
//!   is busy `interval` cycles per instruction and D is ready
//!   `max(latency, interval)` cycles after issue, as for any custom unit;
//!   else the unit is busy `ceil(m*n*k / macs_per_cycle)` cycles and D is
//!   ready `latency` cycles after that, the timing of `tmac` on a matrix
//!   unit with that rate and latency).
//! * `builtin:sg_dot`: an SG-wide dot product per register: `D[lane][r] =
//!   sum over the active lanes l, in lane order, of A[l][r] * B[l][r]` (f32,
//!   one fused multiply-add per term), given to every active lane.

use super::{GpuCustomUnit, GpuUnitImpl, SgCall, SgReply};
use crate::gpu::isa::{Tile, Ty};
use crate::gpu::matrix::{self, Frag};
use crate::types::{SimError, SimResult};

/// The built-in kinds, for validation messages.
pub const KINDS: &[&str] = &["tile_mma", "sg_dot"];

/// A built-in unit for CU `cu` (one instance per CU).
pub fn make(u: &GpuCustomUnit, _cu: u32) -> SimResult<Box<dyn GpuUnitImpl>> {
    let kind = u.impl_.strip_prefix("builtin:").unwrap_or(&u.impl_);
    let bad = |m: String| SimError::Config(format!("gpu: custom unit `{}` ({}): {m}", u.name, u.impl_));
    let int = |key: &str, default: u64| -> SimResult<u64> {
        match u.params.get(key) {
            None => Ok(default),
            Some(v) => v.as_u64().ok_or_else(|| bad(format!("param `{key}` must be a non-negative integer"))),
        }
    };
    let allowed: &[&str] = match kind {
        "tile_mma" => &["m", "n", "k", "input", "macs_per_cycle"],
        "sg_dot" => &[],
        _ => return Err(bad(format!("unknown built-in GPU unit (available: {})", KINDS.join(", ")))),
    };
    if let Some(k) = u.params.keys().find(|k| !allowed.contains(&k.as_str())) {
        let ok = if allowed.is_empty() { "none".to_string() } else { allowed.join(", ") };
        return Err(bad(format!("unknown param `{k}` (params: {ok})")));
    }
    match kind {
        "tile_mma" => {
            let (m, n, k) = (int("m", 16)?, int("n", 16)?, int("k", 16)?);
            let tile = match (m, n, k) {
                (8, 8, 8) => Tile::M8n8k8,
                (16, 16, 16) => Tile::M16n16k16,
                _ => return Err(bad(format!("tile {m}x{n}x{k} is not supported (8x8x8 or 16x16x16)"))),
            };
            let input = match u.params.get("input") {
                None => Ty::F16,
                // `i8` is another name of `s8`.
                Some(v) => match v.as_str().map(|t| if t == "i8" { "s8" } else { t }).and_then(Ty::parse) {
                    Some(t @ (Ty::F16 | Ty::Bf16 | Ty::S8 | Ty::U8)) => t,
                    _ => {
                        return Err(bad("param `input` must be \"f16\", \"bf16\", \"s8\" (or \"i8\") or \"u8\"".into()))
                    }
                },
            };
            let acc = if matches!(input, Ty::S8 | Ty::U8) { Ty::S32 } else { Ty::F32 };
            let rate = int("macs_per_cycle", 0)?;
            let busy = match rate {
                0 => None,
                r => Some(u32::try_from(matrix::macs(tile).div_ceil(r)).unwrap_or(u32::MAX).max(1)),
            };
            Ok(Box::new(TileMma { tile, acc, input, busy, latency: u.latency.max(1) }))
        }
        _ => Ok(Box::new(SgDot)),
    }
}

/// The error of an operand whose register count does not fit the unit.
fn regs_error(what: &str, name: &str, want: usize, got: u8, ws: u32) -> String {
    format!("the {name} operand of {what} takes {want} register(s) per lane with an SG of {ws} lanes, found {got}")
}

fn full_mask(ws: u32) -> u64 {
    if ws >= 64 {
        u64::MAX
    } else {
        (1u64 << ws) - 1
    }
}

struct TileMma {
    tile: Tile,
    acc: Ty,
    input: Ty,
    /// Busy cycles per instruction (from `macs_per_cycle`; None: the
    /// unit's `interval`).
    busy: Option<u32>,
    /// The unit's latency: with a rate, D is ready this many cycles after
    /// the unit finishes, as `tmac`'s.
    latency: u32,
}

impl GpuUnitImpl for TileMma {
    fn execute(&mut self, c: &SgCall, srcs: [&[u32]; 3], dst: &mut [u32]) -> Result<SgReply, String> {
        let ws = c.sg_size;
        let (m, n, k) = self.tile.dims();
        let what = format!("tile_mma {m}x{n}x{k}.{}", self.input.name());
        if c.active != full_mask(ws) {
            return Err(format!(
                "{what} needs a full, converged SG, but only {} of {ws} lanes are active",
                c.active.count_ones()
            ));
        }
        for (i, (frag, name)) in [(Frag::A, "A"), (Frag::B, "B"), (Frag::Acc, "C")].into_iter().enumerate() {
            let want = matrix::regs_per_lane(self.tile, frag, self.input, ws as usize);
            if c.src_regs[i] as usize != want {
                return Err(regs_error(&what, name, want, c.src_regs[i], ws));
            }
        }
        let want = matrix::regs_per_lane(self.tile, Frag::Acc, self.input, ws as usize);
        if c.dst_regs as usize != want {
            return Err(regs_error(&what, "D", want, c.dst_regs, ws));
        }
        // Lane-major words are the fragment's word order (word w is in lane
        // w / R, register w % R).
        let words = |f: Frag| matrix::words(self.tile, f, self.input);
        let d = matrix::execute(
            self.tile,
            self.acc,
            self.input,
            &srcs[0][..words(Frag::A)],
            &srcs[1][..words(Frag::B)],
            &srcs[2][..words(Frag::Acc)],
        );
        dst[..d.len()].copy_from_slice(&d);
        // With a rate, the timing of `tmac`: busy, then `latency` more.
        Ok(SgReply { latency: self.busy.map(|b| b.saturating_add(self.latency)), busy: self.busy })
    }
}

struct SgDot;

impl GpuUnitImpl for SgDot {
    fn execute(&mut self, c: &SgCall, srcs: [&[u32]; 3], dst: &mut [u32]) -> Result<SgReply, String> {
        let r = c.dst_regs as usize;
        if c.src_regs[0] as usize != r || c.src_regs[1] as usize != r {
            return Err(format!(
                "sg_dot needs A, B and D of the same register count (D {r}, A {}, B {})",
                c.src_regs[0], c.src_regs[1]
            ));
        }
        let ws = c.sg_size as usize;
        for reg in 0..r {
            let mut s = 0.0f32;
            let mut m = c.active & full_mask(c.sg_size);
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                let (a, b) = (f32::from_bits(srcs[0][l * r + reg]), f32::from_bits(srcs[1][l * r + reg]));
                s = libm::fmaf(a, b, s);
            }
            let bits = if s.is_nan() { crate::gpu::sm::CANONICAL_NAN } else { s.to_bits() };
            for l in 0..ws {
                if c.active >> l & 1 == 1 {
                    dst[l * r + reg] = bits;
                }
            }
        }
        Ok(SgReply::default())
    }
}
