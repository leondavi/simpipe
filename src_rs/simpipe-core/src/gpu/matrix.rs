//! The matrix unit: SG-wide tile multiply-accumulate (`tmac`).
//!
//! `tmac.<shape>.<acc>.<in> D, A, B, C` computes `D = A x B + C` for an
//! M x K tile A, a K x N tile B and M x N tiles C and D, cooperatively over
//! the lanes of one sub-group (SG). Inputs are f16 or bf16 with f32
//! accumulation, or 8-bit integers (s8, u8) with s32 accumulation.
//!
//! **Fragment layout.** Each tile is held in the registers of the SG as a
//! *fragment*. The tile's elements are taken in row-major order and packed
//! into 32-bit words, element 0 of a word in its low bits (two 16-bit or four
//! 8-bit inputs per word, one 32-bit accumulator per word). Word `w` of
//! the packed tile lives in lane `w / R`, register `base + w % R` of that
//! lane, where `R = ceil(words / SG size)` is the fragment's register count
//! per lane: lane 0 holds the first `R` words, lane 1 the next `R`, and so
//! on. A fragment is therefore the tile's row-major memory image cut into
//! SG-size consecutive pieces, and one (vector) load per lane fills it.
//!
//! Accumulation is defined exactly: for each output element, starting from
//! C, the K products are added in order of k with one f32 fused
//! multiply-add each (`acc = fma(a[i][k], b[k][j], acc)`, round to nearest
//! even), or with wrapping 32-bit integer arithmetic.

use super::isa::{Tile, Ty};
use super::sm::CANONICAL_NAN;

/// Which tile of `D = A x B + C` a fragment holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frag {
    A,
    B,
    /// C or D (the accumulators).
    Acc,
}

/// Input elements packed per 32-bit word.
pub fn per_word(input: Ty) -> usize {
    match input {
        Ty::U8 | Ty::S8 => 4,
        _ => 2,
    }
}

/// Packed 32-bit words of a fragment's whole tile.
pub fn words(tile: Tile, frag: Frag, input: Ty) -> usize {
    let (m, n, k) = tile.dims();
    match frag {
        Frag::A => m * k / per_word(input),
        Frag::B => k * n / per_word(input),
        Frag::Acc => m * n,
    }
}

/// Registers per lane of a fragment for an SG of `ws` lanes.
pub fn regs_per_lane(tile: Tile, frag: Frag, input: Ty, ws: usize) -> usize {
    words(tile, frag, input).div_ceil(ws.max(1))
}

/// Multiply-accumulates of one `tmac`.
pub fn macs(tile: Tile) -> u64 {
    let (m, n, k) = tile.dims();
    (m * n * k) as u64
}

/// The valid (accumulator, input) type pairs.
pub fn valid_types(acc: Ty, input: Ty) -> bool {
    matches!((acc, input), (Ty::F32, Ty::F16 | Ty::Bf16) | (Ty::S32, Ty::S8 | Ty::U8))
}

/// Element `idx` of a packed input tile, as f32 bits or as an integer.
#[inline]
fn input_elem(words: &[u32], idx: usize, input: Ty) -> (f32, i32) {
    let pw = per_word(input);
    let w = words[idx / pw];
    let sub = idx % pw;
    match input {
        Ty::F16 | Ty::Bf16 => {
            let h = (w >> (16 * sub)) as u16;
            let fmt = input.half().unwrap();
            (f32::from_bits(super::f16::to_f32_bits(h, fmt)), 0)
        }
        Ty::S8 => (0.0, (w >> (8 * sub)) as u8 as i8 as i32),
        _ => (0.0, (w >> (8 * sub)) as u8 as i32),
    }
}

/// Compute `D = A x B + C` on whole packed tiles (`a`, `b` and `c` in word
/// order, see the module documentation); returns D's words.
pub fn execute(tile: Tile, acc: Ty, input: Ty, a: &[u32], b: &[u32], c: &[u32]) -> Vec<u32> {
    let (m, n, k) = tile.dims();
    let mut d = vec![0u32; m * n];
    let float = acc == Ty::F32;
    for i in 0..m {
        for j in 0..n {
            let c0 = c[i * n + j];
            if float {
                let mut s = f32::from_bits(c0);
                for kk in 0..k {
                    let (x, _) = input_elem(a, i * k + kk, input);
                    let (y, _) = input_elem(b, kk * n + j, input);
                    s = libm::fmaf(x, y, s);
                }
                d[i * n + j] = if s.is_nan() { CANONICAL_NAN } else { s.to_bits() };
            } else {
                let mut s = c0 as i32;
                for kk in 0..k {
                    let (_, x) = input_elem(a, i * k + kk, input);
                    let (_, y) = input_elem(b, kk * n + j, input);
                    s = s.wrapping_add(x.wrapping_mul(y));
                }
                d[i * n + j] = s as u32;
            }
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragment_sizes() {
        // 8x8x8 f16 on 32 lanes: A and B one register, C two.
        assert_eq!(regs_per_lane(Tile::M8n8k8, Frag::A, Ty::F16, 32), 1);
        assert_eq!(regs_per_lane(Tile::M8n8k8, Frag::B, Ty::Bf16, 32), 1);
        assert_eq!(regs_per_lane(Tile::M8n8k8, Frag::Acc, Ty::F16, 32), 2);
        // 16x16x16: 4, 4, 8; s8 inputs take half the registers.
        assert_eq!(regs_per_lane(Tile::M16n16k16, Frag::A, Ty::F16, 32), 4);
        assert_eq!(regs_per_lane(Tile::M16n16k16, Frag::A, Ty::S8, 32), 2);
        assert_eq!(regs_per_lane(Tile::M16n16k16, Frag::Acc, Ty::S8, 32), 8);
        // Smaller SGs hold more per lane; an SG wider than the tile leaves
        // its last lanes empty.
        assert_eq!(regs_per_lane(Tile::M8n8k8, Frag::A, Ty::F16, 8), 4);
        assert_eq!(regs_per_lane(Tile::M8n8k8, Frag::A, Ty::S8, 64), 1);
    }

    #[test]
    fn integer_tile_matches_the_definition() {
        let (m, n, k) = Tile::M8n8k8.dims();
        let av: Vec<i32> = (0..m * k).map(|i| (i as i32 * 37 % 255) - 127).collect();
        let bv: Vec<i32> = (0..k * n).map(|i| (i as i32 * 91 % 251) - 125).collect();
        let pack = |v: &[i32]| -> Vec<u32> {
            v.chunks(4)
                .map(|c| c.iter().enumerate().fold(0u32, |w, (s, &x)| w | ((x as u8 as u32) << (8 * s))))
                .collect()
        };
        let c: Vec<u32> = (0..m * n).map(|i| i as u32 * 1000).collect();
        let d = execute(Tile::M8n8k8, Ty::S32, Ty::S8, &pack(&av), &pack(&bv), &c);
        for i in 0..m {
            for j in 0..n {
                let want: i32 =
                    (i * n + j) as i32 * 1000 + (0..k).map(|kk| av[i * k + kk] * bv[kk * n + j]).sum::<i32>();
                assert_eq!(d[i * n + j] as i32, want);
            }
        }
    }
}
