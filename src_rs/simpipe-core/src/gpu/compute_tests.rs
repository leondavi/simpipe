//! Tests of the compute extensions: bit manipulation, 16-bit floats,
//! `dot4`, vector loads and stores, shuffle segments, `atom.noret`, named
//! barriers, the matrix unit, the per-instruction profile and roofline, and
//! the relaxed memory model. Results are compared with independent scalar
//! references; timing with closed-form expectations.

use super::f16::{self, Half, HalfOp};
use super::isa::Rnd;
use super::*;

macro_rules! example {
    ($name:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/", $name))
    };
}

fn rng(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 16) as u32
}

fn small() -> Gpu {
    Gpu::from_preset("edu-small").unwrap()
}

/// Run `src` with one input word per thread in each of `inputs`, `outs`
/// output words per thread; returns the outputs, thread-major. Parameters:
/// the input buffers in order, then the output buffer.
fn per_thread(g: &mut Gpu, src: &str, inputs: &[Vec<u32>], outs: usize) -> (Vec<u32>, LaunchStats) {
    let n = inputs[0].len() as u32;
    let k = Gpu::assemble(src).unwrap();
    let mut params = Vec::new();
    for v in inputs {
        let a = g.alloc(4 * v.len() as u64);
        g.write_u32s(a, v);
        params.push(a as u32);
    }
    let o = g.alloc(4 * (n as usize * outs) as u64);
    params.push(o as u32);
    let s = g.launch(&k, [n / 64, 1, 1], [64, 1, 1], &params).unwrap();
    (g.read_u32s(o, n as usize * outs), s)
}

/// Load thread `tid`'s word of buffers [0], [1], [2] into r6, r7, r8 and
/// point r9 at its `outs` output words (buffer [3]).
fn prologue(outs: u32) -> String {
    format!(
        "ld.arg r0, [0]\nld.arg r1, [1]\nld.arg r2, [2]\nld.arg r3, [3]\n\
         mov r4, %wgid.x\nmov r5, %wgsize.x\nmov r10, %lid.x\nmad.u32 r4, r4, r5, r10\n\
         shl r5, r4, 2\nadd r10, r0, r5\nld.global.u32 r6, [r10]\nadd r10, r1, r5\nld.global.u32 r7, [r10]\n\
         add r10, r2, r5\nld.global.u32 r8, [r10]\nmul.u32 r9, r4, {}\nadd r9, r9, r3\n",
        4 * outs
    )
}

// ---------------------------------------------------------------------------
// Bit manipulation and dot4
// ---------------------------------------------------------------------------

/// Bit-field extract by definition, one bit at a time.
fn bfe_ref(a: u32, pos: u32, len: u32, signed: bool) -> u32 {
    let (pos, len) = (pos & 0xff, len & 0xff);
    if pos >= 32 {
        return if signed && a >> 31 == 1 { u32::MAX } else { 0 };
    }
    let len = len.min(32 - pos);
    let mut r = 0u32;
    for i in 0..len {
        r |= ((a >> (pos + i)) & 1) << i;
    }
    if signed && len > 0 && (r >> (len - 1)) & 1 == 1 {
        for i in len..32 {
            r |= 1 << i;
        }
    }
    r
}

fn bfi_ref(a: u32, b: u32, pos: u32, len: u32) -> u32 {
    let (pos, len) = (pos & 0xff, len & 0xff);
    let mut r = b;
    for i in 0..len {
        if pos + i < 32 {
            r = (r & !(1 << (pos + i))) | (((a >> i) & 1) << (pos + i));
        }
    }
    r
}

fn perm_ref(a: u32, b: u32, sel: u32) -> u32 {
    let bytes = [
        a as u8,
        (a >> 8) as u8,
        (a >> 16) as u8,
        (a >> 24) as u8,
        b as u8,
        (b >> 8) as u8,
        (b >> 16) as u8,
        (b >> 24) as u8,
    ];
    let mut r = 0u32;
    for i in 0..4 {
        let n = (sel >> (4 * i)) & 0xf;
        let v = if n & 8 != 0 { 0 } else { bytes[(n & 7) as usize] };
        r |= (v as u32) << (8 * i);
    }
    r
}

#[test]
fn bit_operations_and_dot4_match_references() {
    let src = format!(
        ".kernel bits\n{}\
         popcount.b32 r11, r6\nst.global.u32 [r9], r11\n\
         clz.b32 r11, r6\nst.global.u32 [r9+4], r11\n\
         bitrev.b32 r11, r6\nst.global.u32 [r9+8], r11\n\
         and r12, r7, 0xff\nshr r13, r7, 8\nand r13, r13, 0xff\n\
         bfe.u32 r11, r6, r12, r13\nst.global.u32 [r9+12], r11\n\
         bfe.s32 r11, r6, r12, r13\nst.global.u32 [r9+16], r11\n\
         bfi.b32 r11, r6, r8, r12, r13\nst.global.u32 [r9+20], r11\n\
         perm.b32 r11, r6, r8, r7\nst.global.u32 [r9+24], r11\n\
         dot4.s32.s8 r11, r6, r8, r7\nst.global.u32 [r9+28], r11\n\
         dot4.u32.u8 r11, r6, r8, r7\nst.global.u32 [r9+32], r11\n\
         bfe.u32 r11, r6, 4, 8\nst.global.u32 [r9+36], r11\n",
        prologue(10)
    );
    let mut seed = 0x1234_5678_9abc_def0u64;
    let n = 512;
    let mut a: Vec<u32> = (0..n).map(|_| rng(&mut seed)).collect();
    let mut b: Vec<u32> = (0..n).map(|_| rng(&mut seed)).collect();
    let c: Vec<u32> = (0..n).map(|_| rng(&mut seed)).collect();
    // Edge cases: zero, all ones, positions and lengths at and past 32.
    a[0] = 0;
    a[1] = u32::MAX;
    a[2] = 0x8000_0000;
    for (i, (p, l)) in [(0, 32), (31, 1), (32, 4), (28, 8), (0, 0), (40, 3), (5, 200)].into_iter().enumerate() {
        b[3 + i] = (b[3 + i] & 0xffff_0000) | (l << 8) | p;
        a[3 + i] = if i % 2 == 0 { 0xdead_beef } else { 0x7654_3210 };
    }
    let mut g = small();
    let (out, s) = per_thread(&mut g, &src, &[a.clone(), b.clone(), c.clone()], 10);
    for i in 0..n {
        let (x, y, z) = (a[i], b[i], c[i]);
        let (pos, len) = (y & 0xff, (y >> 8) & 0xff);
        let o = &out[i * 10..i * 10 + 10];
        assert_eq!(o[0], x.count_ones(), "popc {x:#x}");
        assert_eq!(o[1], x.leading_zeros(), "clz {x:#x}");
        assert_eq!(o[2], (0..32).fold(0, |r, k| r | (((x >> k) & 1) << (31 - k))), "brev {x:#x}");
        assert_eq!(o[3], bfe_ref(x, pos, len, false), "bfe.u32 {x:#x} {pos} {len}");
        assert_eq!(o[4], bfe_ref(x, pos, len, true), "bfe.s32 {x:#x} {pos} {len}");
        assert_eq!(o[5], bfi_ref(x, z, pos, len), "bfi {x:#x} {z:#x} {pos} {len}");
        assert_eq!(o[6], perm_ref(x, z, y), "perm {x:#x} {z:#x} {y:#x}");
        let dot = |sx: bool| -> u32 {
            let e =
                |w: u32, k: u32| if sx { (w >> (8 * k)) as u8 as i8 as i64 } else { ((w >> (8 * k)) & 0xff) as i64 };
            ((0..4).map(|k| e(x, k) * e(z, k)).sum::<i64>() + y as i32 as i64 * sx as i64 + y as i64 * !sx as i64)
                as u32
        };
        assert_eq!(o[7], dot(true), "dot4.s8 {x:#x} {z:#x}");
        assert_eq!(o[8], dot(false), "dot4.u8 {x:#x} {z:#x}");
        assert_eq!(o[9], (x >> 4) & 0xff);
    }
    // dot4: eight 8-bit operations per lane, twice per thread.
    assert_eq!(s.flops.int8, 2 * 8 * n as u64);
}

// ---------------------------------------------------------------------------
// 16-bit floats
// ---------------------------------------------------------------------------

#[test]
fn packed_half_operations_match_the_software_reference() {
    let ops = ["add", "sub", "mul", "min", "max"];
    let mut body = String::new();
    let mut slot = 0;
    for ty in ["f16x2", "bf16x2"] {
        for op in ops {
            body.push_str(&format!("{op}.{ty} r11, r6, r7\nst.global.u32 [r9+{}], r11\n", 4 * slot));
            slot += 1;
        }
        body.push_str(&format!("fma.rn.{ty} r11, r6, r7, r8\nst.global.u32 [r9+{}], r11\n", 4 * slot));
        slot += 1;
        body.push_str(&format!("neg.{ty} r11, r6\nst.global.u32 [r9+{}], r11\n", 4 * slot));
        slot += 1;
        body.push_str(&format!("abs.{ty} r11, r7\nst.global.u32 [r9+{}], r11\n", 4 * slot));
        slot += 1;
    }
    // Conversions: unpack element 0, pack two f32 (rounded), directed modes.
    body.push_str(&format!("cvt.f32.f16 r11, r6\nst.global.u32 [r9+{}], r11\n", 4 * slot));
    body.push_str(&format!("cvt.f32.bf16 r11, r7\nst.global.u32 [r9+{}], r11\n", 4 * (slot + 1)));
    body.push_str(&format!("cvt.rn.f16x2.f32 r11, r6, r7\nst.global.u32 [r9+{}], r11\n", 4 * (slot + 2)));
    body.push_str(&format!("cvt.rz.bf16.f32 r11, r8\nst.global.u32 [r9+{}], r11\n", 4 * (slot + 3)));
    body.push_str(&format!("cvt.rm.f16.f32 r11, r8\nst.global.u32 [r9+{}], r11\n", 4 * (slot + 4)));
    let nout = slot + 5;
    let src = format!(".kernel halves\n{}{body}", prologue(nout as u32));
    let mut seed = 0xfeed_f00d_u64;
    let n = 1024;
    let pick = |seed: &mut u64| -> u32 {
        // Mostly moderate magnitudes (so sums and products are inexact and
        // in range), some extremes.
        let r = rng(seed);
        if r.is_multiple_of(16) {
            rng(seed)
        } else {
            let h = |v: u32| (0x3000 + (v % 0x1800)) | ((v >> 15) & 1) << 15;
            h(r) | (h(rng(seed)) << 16)
        }
    };
    let a: Vec<u32> = (0..n).map(|_| pick(&mut seed)).collect();
    let b: Vec<u32> = (0..n).map(|_| pick(&mut seed)).collect();
    let c: Vec<u32> = (0..n).map(|_| pick(&mut seed)).collect();
    let mut g = small();
    let (out, s) = per_thread(&mut g, &src, &[a.clone(), b.clone(), c.clone()], nout);
    let hops = [HalfOp::Add, HalfOp::Sub, HalfOp::Mul, HalfOp::Min, HalfOp::Max];
    for i in 0..n {
        let o = &out[i * nout..(i + 1) * nout];
        let mut k = 0;
        for fmt in [Half::F16, Half::Bf16] {
            let both = |op: HalfOp, x: u32, y: u32, z: u32| -> u32 {
                f16::half_op(op, fmt, x as u16, y as u16, z as u16) as u32
                    | (f16::half_op(op, fmt, (x >> 16) as u16, (y >> 16) as u16, (z >> 16) as u16) as u32) << 16
            };
            for &op in &hops {
                assert_eq!(o[k], both(op, a[i], b[i], 0), "{op:?} {fmt:?} {:#x} {:#x}", a[i], b[i]);
                k += 1;
            }
            assert_eq!(o[k], both(HalfOp::Fma, a[i], b[i], c[i]), "fma {fmt:?}");
            assert_eq!(o[k + 1], a[i] ^ 0x8000_8000, "neg");
            assert_eq!(o[k + 2], b[i] & 0x7fff_7fff, "abs");
            k += 3;
        }
        assert_eq!(o[k], f16::to_f32_bits(a[i] as u16, Half::F16));
        assert_eq!(o[k + 1], f16::to_f32_bits(b[i] as u16, Half::Bf16));
        let pack = f16::from_f32_bits(a[i], Half::F16, Rnd::Nearest) as u32
            | (f16::from_f32_bits(b[i], Half::F16, Rnd::Nearest) as u32) << 16;
        assert_eq!(o[k + 2], pack);
        assert_eq!(o[k + 3], f16::from_f32_bits(c[i], Half::Bf16, Rnd::Zero) as u32);
        assert_eq!(o[k + 4], f16::from_f32_bits(c[i], Half::F16, Rnd::Down) as u32);
    }
    // add, sub, mul: one operation per element (two per register); fma two.
    assert_eq!(s.flops.fp16, n as u64 * 2 * (3 + 2));
    assert_eq!(s.flops.bf16, n as u64 * 2 * (3 + 2));
}

/// 16-bit storage: `ld.global.f16` loads the bits zero-extended, `st`
/// writes two bytes, immediates are rounded to the format.
#[test]
fn half_loads_stores_and_immediates() {
    let k = Gpu::assemble(
        ".kernel h\nld.arg r0, [0]\nld.arg r1, [1]\nmov r2, %lid.x\nshl r3, r2, 1\nadd r4, r0, r3\n\
         ld.global.f16 r5, [r4]\ncvt.f32.f16 r6, r5\nadd.f32 r6, r6, 1.0\ncvt.rn.f16.f32 r7, r6\nadd r8, r1, r3\n\
         st.global.f16 [r8], r7\nmov.f16x2 r9, 1.5\nmov.bf16x2 r10, -2.0\n",
    )
    .unwrap();
    assert_eq!(k.instrs.iter().find(|i| i.mnemonic == "mov.f16x2").unwrap().srcs[0], isa::Operand::Imm(0x3e00_3e00));
    assert_eq!(k.instrs.iter().find(|i| i.mnemonic == "mov.bf16x2").unwrap().srcs[0], isa::Operand::Imm(0xc000_c000));
    let mut g = small();
    let n = 64;
    let vals: Vec<u16> =
        (0..n).map(|i| f16::from_f32_bits((i as f32 * 0.25 - 3.0).to_bits(), Half::F16, Rnd::Nearest)).collect();
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (a, o) = (g.alloc(2 * n as u64), g.alloc(2 * n as u64));
    g.write(a, &bytes);
    g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[a as u32, o as u32]).unwrap();
    let mut out = vec![0u8; 2 * n];
    g.read(o, &mut out);
    for i in 0..n {
        let want = f16::to_f64(vals[i], Half::F16) + 1.0;
        let got = f16::to_f64(u16::from_le_bytes([out[2 * i], out[2 * i + 1]]), Half::F16);
        assert_eq!(got, want, "element {i}");
    }
}

// ---------------------------------------------------------------------------
// Vector loads and stores
// ---------------------------------------------------------------------------

/// A v4 copy moves the same data as four scalar copies with a quarter of
/// the instructions; its coalescing accounts for 16 bytes per lane.
#[test]
fn vector_loads_and_stores_copy_and_coalesce() {
    let v4 = ".kernel copy4\nld.arg r0, [0]\nld.arg r1, [1]\nmov r2, %wgid.x\nmov r3, %wgsize.x\nmov r4, %lid.x\n\
              mad.u32 r5, r2, r3, r4\nshl r5, r5, 4\nadd r6, r0, r5\nadd r7, r1, r5\n\
              ld.global.v4.u32 {r8, r9, r10, r11}, [r6]\nst.global.v4.u32 [r7], {r8..r11}\n";
    let v2 = ".kernel copy2\nld.arg r0, [0]\nld.arg r1, [1]\nmov r2, %wgid.x\nmov r3, %wgsize.x\nmov r4, %lid.x\n\
              mad.u32 r5, r2, r3, r4\nshl r5, r5, 3\nadd r6, r0, r5\nadd r7, r1, r5\n\
              ld.global.v2.f32 {r8, r9}, [r6]\nst.global.v2.f32 [r7], {r8, r9}\n";
    let n = 4096u32;
    let data: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761)).collect();
    for (src, per) in [(v4, 4u32), (v2, 2)] {
        let k = Gpu::assemble(src).unwrap();
        let mut g = small();
        let (a, b) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        g.write_u32s(a, &data);
        let threads = n / per;
        let s = g.launch(&k, [threads / 128, 1, 1], [128, 1, 1], &[a as u32, b as u32]).unwrap();
        assert_eq!(g.read_u32s(b, n as usize), data, "v{per}");
        // Every byte read once and written once, in whole sectors.
        assert_eq!(s.global_load_transactions, 4 * n as u64 / 32, "v{per}");
        assert_eq!(s.global_store_transactions, 4 * n as u64 / 32, "v{per}");
        assert_eq!(s.global_requested_bytes, 2 * 4 * n as u64);
        assert!((s.coalescing_efficiency - 1.0).abs() < 1e-12);
        assert_eq!(s.global_load_insts, (threads / 32) as u64);
        // A full SG moves 32 x 16 B = 4 segments per v4 instruction.
        let ld = s.pc_profile.iter().find(|p| p.text.starts_with("ld.global")).unwrap();
        assert_eq!(ld.transactions, ld.execs * per as u64);
        assert_eq!(ld.sectors, ld.execs * 4 * per as u64);
    }
}

/// Vector local-memory accesses: a v4 access by 32 lanes needs four
/// rounds of 32 bank accesses, which are not counted as bank conflicts; a
/// strided v2 access that maps two lanes to each bank pair conflicts.
#[test]
fn vector_local_memory_bank_rounds() {
    let k = Gpu::assemble(
        ".kernel lv\n.local 2048\nmov r0, %lid.x\nshl r1, r0, 4\nmov r2, %lid.x\nadd r3, r2, 1\nadd r4, r2, 2\nadd r5, r2, 3\n\
         st.local.v4.u32 [r1], {r2..r5}\nld.local.v4.u32 {r6..r9}, [r1]\nadd r10, r6, r9\nld.arg r11, [0]\n\
         shl r12, r0, 2\nadd r12, r12, r11\nst.global.u32 [r12], r10\n",
    )
    .unwrap();
    let mut g = small();
    let o = g.alloc(4 * 32);
    let s = g.launch(&k, [1, 1, 1], [32, 1, 1], &[o as u32]).unwrap();
    assert_eq!(g.read_u32s(o, 32), (0..32).map(|t| 2 * t + 3).collect::<Vec<u32>>());
    assert_eq!(s.shared_bank_conflicts, 0);
    // Two accesses of four bank rounds each.
    assert_eq!(s.sm_activity[0].smem_busy, 8);
    assert_eq!(s.local_bank_rounds, 8);
    assert_eq!(s.mem_bytes.local, 2 * 32 * 16);
    // The energy model charges each bank round: four times what the same
    // accesses with one word per lane cost (it used to charge a vector
    // access as one).
    let scalar = Gpu::assemble(
        ".kernel ls\n.local 2048\nmov r0, %lid.x\nshl r1, r0, 2\nst.local.u32 [r1], r0\nld.local.u32 r6, [r1]\n\
         ld.arg r11, [0]\nadd r12, r1, r11\nst.global.u32 [r12], r6\n",
    )
    .unwrap();
    let s1 = g.launch(&scalar, [1, 1, 1], [32, 1, 1], &[o as u32]).unwrap();
    assert_eq!(s1.local_bank_rounds, 2);
    let local = |s: &LaunchStats| s.energy.components.iter().find(|c| c.name == "cu.local").unwrap().dynamic_j;
    assert!((local(&s) / local(&s1) - 4.0).abs() < 1e-9, "{} vs {}", local(&s), local(&s1));
    // Misaligned vector accesses fault.
    let k = Gpu::assemble(".kernel bad\n.local 64\nmov r1, 8\nld.local.v4.u32 {r2..r5}, [r1]\n").unwrap();
    let e = g.launch(&k, [1, 1, 1], [1, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("misaligned 16-byte access"), "{e}");
}

// ---------------------------------------------------------------------------
// Shuffle segments, red, named barriers
// ---------------------------------------------------------------------------

#[test]
fn shuffle_segments_stay_within_their_segment() {
    // Each lane's value is its lane id; shuffles over segments of 8 lanes.
    let k = Gpu::assemble(
        ".kernel seg\nld.arg r0, [0]\nmov r1, %lane\nmov r2, %lid.x\nshl r3, r2, 4\nadd r3, r3, r0\n\
         sgshuffle.down.b32 r4, r1, 3, 8\nst.global.u32 [r3], r4\nsgshuffle.up.b32 r4, r1, 2, 8\nst.global.u32 [r3+4], r4\n\
         sgshuffle.idx.b32 r4, r1, 13, 8\nst.global.u32 [r3+8], r4\nsgshuffle.bfly.b32 r4, r1, 9, 8\nst.global.u32 [r3+12], r4\n",
    )
    .unwrap();
    for exec in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.exec_model = exec;
        let mut g = Gpu::new(cfg).unwrap();
        let o = g.alloc(4 * 4 * 64);
        g.launch(&k, [1, 1, 1], [64, 1, 1], &[o as u32]).unwrap();
        let out = g.read_u32s(o, 4 * 64);
        for t in 0..64u32 {
            let l = t % 32;
            let base = l & !7;
            let down = if l % 8 + 3 < 8 { l + 3 } else { l };
            let up = if l % 8 >= 2 { l - 2 } else { l };
            let idx = base + 13 % 8;
            // xor 9 leaves the segment (9 >= 8): the lane keeps its value.
            let bfly = l;
            let o = &out[4 * t as usize..4 * t as usize + 4];
            assert_eq!(o, [down, up, idx, bfly], "{exec:?} thread {t}");
        }
    }
    let e = Gpu::assemble("sgshuffle.down.b32 r1, r2, 1, 6").unwrap_err().to_string();
    assert!(e.contains("power of two"), "{e}");
}

/// `atom.noret` performs the atomic without a result, so the SG does not wait for
/// it; the histogram is the same as with `atom`.
#[test]
fn red_reduces_without_a_result() {
    let mk = |op: &str| {
        format!(
            ".kernel h\nld.arg r0, [0]\nld.arg r1, [1]\nmov r2, %wgid.x\nmov r3, %wgsize.x\nmov r4, %lid.x\n\
             mad.u32 r5, r2, r3, r4\nshl r6, r5, 2\nadd r6, r6, r0\nld.global.u32 r7, [r6]\nand r7, r7, 63\n\
             shl r7, r7, 2\nadd r7, r7, r1\n{op}\natom.noret.local.add.u32 [r8], 1\n"
        )
    };
    let n = 2048u32;
    let mut seed = 99u64;
    let data: Vec<u32> = (0..n).map(|_| rng(&mut seed)).collect();
    let mut want = vec![0u32; 64];
    for d in &data {
        want[(d & 63) as usize] += 1;
    }
    let mut results = Vec::new();
    for op in ["atom.global.add.u32 r9, [r7], 1\nmov r8, 0", "atom.noret.global.add.u32 [r7], 1\nmov r8, 0"] {
        let src = mk(op).replace(".kernel h\n", ".kernel h\n.local 4\n");
        let k = Gpu::assemble(&src).unwrap();
        let mut g = small();
        let (a, h) = (g.alloc(4 * n as u64), g.alloc(4 * 64));
        g.write_u32s(a, &data);
        let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[a as u32, h as u32]).unwrap();
        assert_eq!(g.read_u32s(h, 64), want, "{op}");
        results.push(s);
    }
    assert_eq!(results[0].atomic_insts, results[1].atomic_insts);
    let red = k_find(&results[1], "atom.noret.global");
    assert_eq!(red.execs, (n / 32) as u64);
    // The atomic's result is never waited for.
    assert_eq!(red.stalls.memory, 0);
    let e = Gpu::assemble("atom.noret.global.exch.u32 [r1], r2").unwrap_err().to_string();
    assert!(e.contains("atom.noret needs an operation"), "{e}");
}

fn k_find<'a>(s: &'a LaunchStats, prefix: &str) -> &'a PcProfile {
    s.pc_profile.iter().find(|p| p.text.starts_with(prefix)).unwrap_or_else(|| panic!("no `{prefix}`"))
}

/// Named barriers: in each WG, SG 0 produces a value in local memory and
/// arrives at barrier 1 (`barrier.arrive`) while SG 1 waits there
/// (`barrier.wait 1, 64`); barrier 0 is not involved, so the producer runs on.
#[test]
fn named_barriers_order_a_producer_and_a_consumer() {
    let k = Gpu::assemble(
        ".kernel pc\n.local 256\nld.arg r0, [0]\nmov r1, %lid.x\nshr r2, r1, 5\nand r3, r1, 31\nshl r4, r3, 2\n\
         cmp.ne.u32 p0, r2, 0\n@p0 bra CONSUMER\n\
         mov r5, 0\nWAIT:\nadd r5, r5, 1\ncmp.lt.u32 p1, r5, 50\n@p1 bra WAIT\n\
         mov r6, %wgid.x\nmad.u32 r6, r6, 1000, r3\nst.local.u32 [r4], r6\nbarrier.arrive 1, 64\nexit\n\
         CONSUMER:\nbarrier.wait 1, 64\nld.local.u32 r7, [r4]\nmov r8, %wgid.x\nshl r8, r8, 5\nadd r8, r8, r3\n\
         shl r8, r8, 2\nadd r8, r8, r0\nst.global.u32 [r8], r7\n",
    )
    .unwrap();
    for exec in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.exec_model = exec;
        let mut g = Gpu::new(cfg).unwrap();
        let o = g.alloc(4 * 32 * 8);
        let s = g.launch(&k, [8, 1, 1], [64, 1, 1], &[o as u32]).unwrap();
        let want: Vec<u32> = (0..8u32).flat_map(|b| (0..32).map(move |l| b * 1000 + l)).collect();
        assert_eq!(g.read_u32s(o, 256), want, "{exec:?}");
        assert!(s.barriers >= 8, "{exec:?}: {}", s.barriers);
    }
    // The count must be a multiple of the SG size and fit the WG.
    let k = Gpu::assemble(".kernel b\nbarrier.wait 2, 48\n").unwrap();
    let e = small().launch(&k, [1, 1, 1], [64, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("multiple of the SG size"), "{e}");
    let e = Gpu::assemble("barrier.wait 16").unwrap_err().to_string();
    assert!(e.contains("out of range 0..15"), "{e}");
}

// ---------------------------------------------------------------------------
// Matrix unit
// ---------------------------------------------------------------------------

/// A kernel that loads the A, B and C fragments from packed tiles in memory
/// (lane L's register j holding word L*R + j), runs one `tmac` and stores D
/// the same way. Parameters: A, B, C, D word buffers.
fn tmac_kernel(tile: isa::Tile, acc: &str, input: &str, ws: usize) -> String {
    use matrix::Frag;
    let ity = isa::Ty::parse(input).unwrap();
    let r = |f| matrix::regs_per_lane(tile, f, ity, ws);
    let (ra, rb, rc) = (r(Frag::A), r(Frag::B), r(Frag::Acc));
    let (ba, bb, bc) = (10, 10 + ra, 10 + ra + rb);
    let mut s =
        String::from(".kernel t\nld.arg r0, [0]\nld.arg r1, [1]\nld.arg r2, [2]\nld.arg r3, [3]\nmov r4, %lane\n");
    for (base, n, p) in [(ba, ra, 0), (bb, rb, 1), (bc, rc, 2)] {
        let words = matrix::words(tile, [Frag::A, Frag::B, Frag::Acc][p], ity);
        s.push_str(&format!("mul.u32 r5, r4, {}\nadd r5, r5, r{p}\n", 4 * n));
        for j in 0..n {
            // Lanes past the tile's last word hold nothing.
            s.push_str(&format!("mul.u32 r6, r4, {n}\nadd r6, r6, {j}\ncmp.lt.u32 p0, r6, {words}\n"));
            s.push_str(&format!("@p0 ld.global.b32 r{}, [r5+{}]\n", base + j, 4 * j));
        }
    }
    let v = |b: usize, n: usize| format!("{{r{}..r{}}}", b, b + n - 1);
    s.push_str(&format!(
        "tmac.{}.{acc}.{input} {}, {}, {}, {}\n",
        tile.name(),
        v(bc, rc),
        v(ba, ra),
        v(bb, rb),
        v(bc, rc)
    ));
    let words = matrix::words(tile, Frag::Acc, ity);
    s.push_str(&format!("mul.u32 r5, r4, {}\nadd r5, r5, r3\n", 4 * rc));
    for j in 0..rc {
        s.push_str(&format!("mul.u32 r6, r4, {rc}\nadd r6, r6, {j}\ncmp.lt.u32 p0, r6, {words}\n"));
        s.push_str(&format!("@p0 st.global.b32 [r5+{}], r{}\n", 4 * j, bc + j));
    }
    s
}

/// `tmac` against a plain scalar reference: inputs converted to f32 and
/// accumulated with one fused multiply-add per k in order (or 32-bit
/// integer arithmetic), on every shape and type and three SG sizes.
#[test]
fn tmac_matches_a_scalar_reference() {
    let mut seed = 0xabcdefu64;
    for (tile, acc, input) in [
        (isa::Tile::M8n8k8, "f32", "f16"),
        (isa::Tile::M8n8k8, "f32", "bf16"),
        (isa::Tile::M8n8k8, "s32", "s8"),
        (isa::Tile::M16n16k16, "f32", "f16"),
        (isa::Tile::M16n16k16, "s32", "u8"),
        (isa::Tile::M16n16k16, "f32", "bf16"),
    ] {
        for ws in [8usize, 32, 64] {
            let (m, n, kk) = tile.dims();
            let ity = isa::Ty::parse(input).unwrap();
            let pw = matrix::per_word(ity);
            let rnd_in = |seed: &mut u64| -> u32 {
                let r = rng(seed);
                match input {
                    "f16" => {
                        f16::from_f32_bits(((r % 2000) as f32 / 100.0 - 10.0).to_bits(), Half::F16, Rnd::Nearest) as u32
                    }
                    "bf16" => {
                        f16::from_f32_bits(((r % 2000) as f32 / 37.0 - 27.0).to_bits(), Half::Bf16, Rnd::Nearest) as u32
                    }
                    _ => r & 0xff,
                }
            };
            let a_el: Vec<u32> = (0..m * kk).map(|_| rnd_in(&mut seed)).collect();
            let b_el: Vec<u32> = (0..kk * n).map(|_| rnd_in(&mut seed)).collect();
            let c: Vec<u32> =
                (0..m * n)
                    .map(|_| {
                        if acc == "f32" {
                            ((rng(&mut seed) % 100) as f32 * 0.5).to_bits()
                        } else {
                            rng(&mut seed) % 1000
                        }
                    })
                    .collect();
            let pack = |v: &[u32]| -> Vec<u32> {
                v.chunks(pw).map(|ch| ch.iter().enumerate().fold(0, |w, (s, &x)| w | (x << (32 / pw * s)))).collect()
            };
            let (pa, pb) = (pack(&a_el), pack(&b_el));
            let mut cfg = preset("edu-small").unwrap();
            cfg.warp_size = ws as u32;
            let mut g = Gpu::new(cfg).unwrap();
            let k = Gpu::assemble(&tmac_kernel(tile, acc, input, ws)).unwrap();
            let bufs: Vec<u64> = [&pa, &pb, &c, &c].iter().map(|v| g.alloc(4 * v.len() as u64)).collect();
            g.write_u32s(bufs[0], &pa);
            g.write_u32s(bufs[1], &pb);
            g.write_u32s(bufs[2], &c);
            let p: Vec<u32> = bufs.iter().map(|&b| b as u32).collect();
            let s = g.launch(&k, [1, 1, 1], [ws as u32, 1, 1], &p).unwrap();
            let d = g.read_u32s(bufs[3], m * n);
            for i in 0..m {
                for j in 0..n {
                    let want = if acc == "f32" {
                        let fmt = if input == "f16" { Half::F16 } else { Half::Bf16 };
                        let x = |h: u32| f16::to_f64(h as u16, fmt) as f32;
                        let mut s = f32::from_bits(c[i * n + j]);
                        for q in 0..kk {
                            s = x(a_el[i * kk + q]).mul_add(x(b_el[q * n + j]), s);
                        }
                        s.to_bits()
                    } else {
                        let x = |v: u32| if input == "s8" { v as u8 as i8 as i32 } else { v as i32 };
                        let mut s = c[i * n + j] as i32;
                        for q in 0..kk {
                            s = s.wrapping_add(x(a_el[i * kk + q]) * x(b_el[q * n + j]));
                        }
                        s as u32
                    };
                    assert_eq!(d[i * n + j], want, "{} {acc}.{input} ws {ws} D[{i}][{j}]", tile.name());
                }
            }
            let ops = 2 * (m * n * kk) as u64;
            assert_eq!(s.flops.matrix_fp16 + s.flops.matrix_int8, ops);
            assert_eq!(s.unit_mix.matrix, 1);
        }
    }
}

/// Matrix-unit timing from first principles: independent `tmac`s of one SG
/// issue every `ceil(MNK / rate)` cycles on its partition's unit; a chain
/// through the accumulator takes that plus `latency` per step.
#[test]
fn tmac_throughput_and_latency() {
    let run = |count: usize, chained: bool, input: &str| -> u64 {
        let mut s = String::from(".kernel tp\n");
        for i in 0..count {
            let d = if chained { 0 } else { 2 * i };
            s.push_str(&format!(
                "tmac.m8n8k8.{}.{input} {{r{d}, r{}}}, r100, r101, {{r{d}, r{}}}\n",
                if input == "s8" { "s32" } else { "f32" },
                d + 1,
                d + 1
            ));
        }
        let k = Gpu::assemble(&s).unwrap();
        small().launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap().cycles
    };
    let cfg = preset("edu-small").unwrap().matrix;
    for (input, rate) in [("f16", cfg.macs_per_cycle), ("s8", cfg.int8_macs_per_cycle)] {
        let busy = 512u64.div_ceil(rate as u64);
        assert_eq!(run(48, false, input) - run(16, false, input), 32 * busy, "{input} throughput");
        assert_eq!(run(48, true, input) - run(16, true, input), 32 * (busy + cfg.latency as u64), "{input} latency");
    }
}

/// The example kernel: bit-exact against a scalar reference, and much
/// faster than the shared-memory tiled f32 matmul on the same data.
#[test]
fn matmul_matrix_unit_example_beats_the_tiled_kernel() {
    let n = 64usize;
    let mut seed = 7u64;
    let ah: Vec<u16> = (0..n * n)
        .map(|_| f16::from_f32_bits(((rng(&mut seed) % 64) as f32 / 16.0 - 2.0).to_bits(), Half::F16, Rnd::Nearest))
        .collect();
    let bh: Vec<u16> = (0..n * n)
        .map(|_| f16::from_f32_bits(((rng(&mut seed) % 64) as f32 / 16.0 - 2.0).to_bits(), Half::F16, Rnd::Nearest))
        .collect();
    let fa: Vec<f32> = ah.iter().map(|&h| f16::to_f64(h, Half::F16) as f32).collect();
    let fb: Vec<f32> = bh.iter().map(|&h| f16::to_f64(h, Half::F16) as f32).collect();
    let mut g = small();
    let k = Gpu::assemble(example!("matmul_matrix_unit.simt")).unwrap();
    let (a, b, c) = (g.alloc(2 * (n * n) as u64), g.alloc(2 * (n * n) as u64), g.alloc(4 * (n * n) as u64));
    g.write(a, &ah.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    g.write(b, &bh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let nt = (n / 16) as u32;
    let s = g.launch(&k, [nt, nt, 1], [32, 1, 1], &[a as u32, b as u32, c as u32, n as u32]).unwrap();
    let got = g.read_f32s(c, n * n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0f32;
            for q in 0..n {
                acc = fa[i * n + q].mul_add(fb[q * n + j], acc);
            }
            assert_eq!(got[i * n + j].to_bits(), acc.to_bits(), "C[{i}][{j}]");
        }
    }
    assert_eq!(s.flops.matrix_fp16, 2 * (n * n * n) as u64);
    // The same product with f32 inputs on the ALUs.
    let tiled = Gpu::assemble(example!("matmul_tiled.simt")).unwrap();
    let mut g2 = small();
    let (a2, b2, c2) = (g2.alloc(4 * (n * n) as u64), g2.alloc(4 * (n * n) as u64), g2.alloc(4 * (n * n) as u64));
    g2.write_f32s(a2, &fa);
    g2.write_f32s(b2, &fb);
    let t = g2.launch(&tiled, [nt, nt, 1], [16, 16, 1], &[a2 as u32, b2 as u32, c2 as u32, n as u32]).unwrap();
    assert_eq!(t.flops.fp32, 2 * (n * n * n) as u64);
    assert!(s.cycles * 3 < t.cycles, "matrix unit {} cycles vs tiled {}", s.cycles, t.cycles);
    // The energy model prices every multiply-accumulate on the matrix unit
    // (n^3 of them at cu.matrix_fp16_pj), and the tiled kernel uses none.
    let macs = (n * n * n) as f64;
    let pj = simpipe_core_param(&g, "cu.matrix_fp16_pj");
    let want = macs * pj * 1e-12;
    let got_j = s.energy.components.iter().find(|p| p.name == "cu.matrix").map_or(0.0, |p| p.dynamic_j);
    assert!((got_j - want).abs() <= 1e-9 * want.max(1e-30), "matrix energy {got_j} J, expected {want} J");
    let tiled_j = t.energy.components.iter().find(|p| p.name == "cu.matrix").map_or(0.0, |p| p.dynamic_j);
    assert_eq!(tiled_j, 0.0);
}

/// The default value of an energy parameter of `g`'s configuration.
fn simpipe_core_param(g: &Gpu, name: &str) -> f64 {
    crate::energy::gpu_params(&g.cfg).iter().find(|p| p.name == name).map(|p| p.value).unwrap()
}

#[test]
fn tmac_configuration_errors() {
    let src = tmac_kernel(isa::Tile::M8n8k8, "f32", "f16", 32);
    let k = Gpu::assemble(&src).unwrap();
    // Fragment sizes are those of the SG size.
    let mut cfg = preset("edu-small").unwrap();
    cfg.warp_size = 16;
    let e = Gpu::new(cfg).unwrap().launch(&k, [1, 1, 1], [16, 1, 1], &[0; 4]).unwrap_err().to_string();
    assert!(
        e.contains("D fragment") && e.contains("takes 4 register(s) per lane with an SG of 16 lanes, found 2"),
        "{e}"
    );
    let mut cfg = preset("edu-small").unwrap();
    cfg.matrix.units = 0;
    let e = Gpu::new(cfg).unwrap().launch(&k, [1, 1, 1], [32, 1, 1], &[0; 4]).unwrap_err().to_string();
    assert!(e.contains("matrix.units = 0"), "{e}");
    let mut cfg = preset("edu-small").unwrap();
    cfg.exec_model = ExecModel::Mimd;
    let e = Gpu::new(cfg).unwrap().launch(&k, [1, 1, 1], [32, 1, 1], &[0; 4]).unwrap_err().to_string();
    assert!(e.contains("not available under exec_model = mimd"), "{e}");
    // Every lane must take part: a partial SG (48 threads in SGs of 32)
    // is named as such, not as a nonexistent thread.
    let k = Gpu::assemble("tmac.m8n8k8.f32.f16 {r0, r1}, r2, r3, {r0, r1}").unwrap();
    let e = small().launch(&k, [1, 1, 1], [48, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("full, converged SG") && e.contains("only 16 of 32 lanes") && e.contains("partial"), "{e}");
    assert!(e.contains("SG 1") && !e.contains("thread 48"), "{e}");
    // A diverged full SG.
    let k = Gpu::assemble("mov r4, %lane\ncmp.lt.u32 p0, r4, 8\n@p0 tmac.m8n8k8.f32.f16 {r0, r1}, r2, r3, {r0, r1}")
        .unwrap();
    let e = small().launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("only 8 of 32 lanes") && e.contains("diverged"), "{e}");
    // Diverged by a branch (the SG's stack holds part of its lanes): not
    // called a partial SG.
    let k = Gpu::assemble(
        "mov r4, %lane\ncmp.lt.u32 p0, r4, 8\n@p0 bra SKIP\ntmac.m8n8k8.f32.f16 {r0, r1}, r2, r3, {r0, r1}\nSKIP:\n",
    )
    .unwrap();
    let e = small().launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("only 24 of 32 lanes") && e.contains("diverged") && !e.contains("partial"), "{e}");
    for (src, want) in [
        ("tmac.m8n8k8.f16.f16 r0, r1, r2, r0", "types must be"),
        ("tmac.f32.f16 r0, r1, r2, r0", "tile shape"),
        ("tmac.m8n8k8.f32.f16 {r0, r2}, r1, r2, r0", "consecutive"),
        ("dot4.s32.u8 r0, r1, r2, r3", "types must be"),
        ("add.f16 r1, r2, r3", "only supported by global/local ld/st and cvt"),
        ("shl.f16x2 r1, r2, 1", "does not support `.f16x2`"),
        ("cvt.s32.f16 r1, r2", "convert to and from .f32 only"),
        ("ld.global.v4.u16 {r0..r3}, [r4]", "32-bit type"),
        ("ld.global.v4.u32 {r0..r2}, [r4]", "needs 4 consecutive registers"),
        ("ld.arg.v2.u32 {r0, r1}, [0]", ".v2 and .v4"),
        ("ld.local.acquire.u32 r1, [r2]", ".acquire is for ld.global"),
    ] {
        let e = Gpu::assemble(src).unwrap_err().to_string();
        assert!(e.contains(want), "{src}: {e}");
    }
}

// ---------------------------------------------------------------------------
// Profile and roofline
// ---------------------------------------------------------------------------

/// The per-instruction profile adds up to the launch totals: issues, thread
/// instructions, stalled slots of every reason, sectors and bank conflicts.
#[test]
fn per_instruction_profile_adds_up_to_the_totals() {
    let check = |s: &LaunchStats, what: &str| {
        let sum = |f: &dyn Fn(&PcProfile) -> u64| s.pc_profile.iter().map(f).sum::<u64>();
        assert_eq!(sum(&|p| p.execs), s.warp_insts, "{what}: execs");
        assert_eq!(sum(&|p| p.thread_execs), s.thread_insts, "{what}: thread execs");
        assert_eq!(sum(&|p| p.stalls.scoreboard), s.stalls.scoreboard, "{what}: scoreboard");
        assert_eq!(sum(&|p| p.stalls.memory), s.stalls.memory, "{what}: memory");
        assert_eq!(sum(&|p| p.stalls.pipeline), s.stalls.pipeline, "{what}: pipeline");
        assert_eq!(sum(&|p| p.stalls.mem_throttle), s.stalls.mem_throttle, "{what}: mem_throttle");
        assert_eq!(sum(&|p| p.stalls.barrier), s.stalls.barrier, "{what}: barrier");
        assert_eq!(
            sum(&|p| p.sectors),
            s.global_load_transactions + s.global_store_transactions + s.global_atomic_transactions,
            "{what}: sectors"
        );
        assert_eq!(sum(&|p| p.bank_conflicts), s.shared_bank_conflicts, "{what}: bank conflicts");
    };
    let n = 256u32;
    for exec in [ExecModel::Simt, ExecModel::Its] {
        for threads in [1, 3] {
            let mut cfg = preset("edu-small").unwrap();
            cfg.exec_model = exec;
            cfg.host_threads = threads;
            cfg.timeline_interval = if threads == 1 { 0 } else { 100 };
            let mut g = Gpu::new(cfg).unwrap();
            let k = Gpu::assemble(example!("matmul_tiled.simt")).unwrap();
            let (a, b, c) = (g.alloc(4 * 64 * 64), g.alloc(4 * 64 * 64), g.alloc(4 * 64 * 64));
            let s = g.launch(&k, [4, 4, 1], [16, 16, 1], &[a as u32, b as u32, c as u32, 64]).unwrap();
            check(&s, &format!("matmul_tiled {exec:?} threads {threads}"));
            let k = Gpu::assemble(example!("histogram_atomic.simt")).unwrap();
            let (d, h) = (g.alloc(4 * n as u64), g.alloc(4 * 256));
            let s = g.launch(&k, [1, 1, 1], [256, 1, 1], &[d as u32, h as u32, n, 256]).unwrap();
            check(&s, &format!("histogram {exec:?} threads {threads}"));
        }
    }
    // The profile of a load names its instruction and line.
    let k = Gpu::assemble(example!("vector_add.simt")).unwrap();
    let mut g = small();
    let (a, b, c) = (g.alloc(4096), g.alloc(4096), g.alloc(4096));
    let s = g.launch(&k, [4, 1, 1], [256, 1, 1], &[a as u32, b as u32, c as u32, 1024]).unwrap();
    let ld = k_find(&s, "ld.global");
    assert_eq!(ld.line, k.instrs[ld.pc as usize].line);
    assert_eq!(ld.execs, 32);
    assert_eq!(ld.sectors, 32 * 4);
    assert!(ld.stalls.total() == 0 || ld.stalls.memory == 0, "the load itself waits on nothing");
    // The add that consumes both loads waits for memory.
    let add = k_find(&s, "add.f32");
    assert!(add.stalls.memory > 0, "{add:?}");
    // Barrier stalls are charged to the barrier, under SIMT and ITS.
    for exec in [ExecModel::Simt, ExecModel::Its] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.exec_model = exec;
        let mut g = Gpu::new(cfg).unwrap();
        let k = Gpu::assemble(example!("reduce_shared.simt")).unwrap();
        let (d, o) = (g.alloc(4 * 4096), g.alloc(4 * 16));
        let s = g.launch(&k, [16, 1, 1], [256, 1, 1], &[d as u32, o as u32, 4096]).unwrap();
        let at_bars: u64 =
            s.pc_profile.iter().filter(|p| p.text.starts_with("barrier.wait")).map(|p| p.stalls.barrier).sum();
        assert!(s.stalls.barrier > 0 && at_bars == s.stalls.barrier, "{exec:?}: {at_bars} of {}", s.stalls.barrier);
    }
}

/// FLOP counts, bytes per level and the roofline bound on kernels with a
/// known balance: a streaming add is memory bound, a long dependent fma
/// chain compute bound.
#[test]
fn roofline_dram_roof_follows_the_gpu_clock() {
    // `dram.bytes_per_cycle` is per DRAM cycle: at twice the GPU clock the
    // DRAM delivers half as many bytes per GPU cycle, and the roof says so.
    let k = Gpu::assemble(example!("vector_add.simt")).unwrap();
    let run = |ghz: f64| {
        let mut cfg = preset("edu-small").unwrap();
        cfg.clock_ghz = ghz;
        let mut g = Gpu::new(cfg.clone()).unwrap();
        let n = 1u32 << 16;
        let (a, b, c) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[a as u32, b as u32, c as u32, n]).unwrap();
        (cfg, s.roofline)
    };
    let (cfg, base) = run(preset("edu-small").unwrap().clock_ghz);
    let (_, fast) = run(2.0 * cfg.clock_ghz);
    let want = cfg.dram.at_clock(cfg.clock_ghz).bytes_per_cycle * cfg.dram.channels as f64;
    assert!((base.peak_dram_bytes_per_cycle - want).abs() < 1e-9);
    assert!((fast.peak_dram_bytes_per_cycle - want / 2.0).abs() < 1e-9, "{}", fast.peak_dram_bytes_per_cycle);
    // GB/s do not depend on the GPU clock, and no launch beats the roof.
    assert!((fast.peak_dram_gbs - base.peak_dram_gbs).abs() < 1e-6);
    for r in [&base, &fast] {
        assert!(r.achieved_dram_bytes_per_cycle <= r.peak_dram_bytes_per_cycle, "{r:?}");
        assert!(r.efficiency <= 1.0 + 1e-9, "{}", r.efficiency);
    }
}

#[test]
fn roofline_classifies_memory_and_compute_bound_kernels() {
    let n = 1u32 << 16;
    let mut g = small();
    let k = Gpu::assemble(example!("saxpy.simt")).unwrap();
    let (x, y) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[x as u32, y as u32, n, 2.0f32.to_bits()]).unwrap();
    assert_eq!(s.flops.fp32, 2 * n as u64, "one fma per element");
    assert_eq!(s.mem_bytes.dram, s.dram.bytes);
    // Two reads and one write of 4 bytes per element reach the DRAM.
    assert_eq!(s.mem_bytes.dram, 12 * n as u64);
    let r = &s.roofline;
    assert_eq!(r.bound, "memory");
    assert_eq!(r.class, "fp32");
    assert!((r.arithmetic_intensity - 2.0 / 12.0).abs() < 1e-12);
    assert!(r.arithmetic_intensity < r.ridge_point);
    assert!((r.peak_dram_gbs - r.peak_dram_bytes_per_cycle * g.cfg.clock_ghz).abs() < 1e-9);
    assert!(r.efficiency > 0.0 && r.efficiency <= 1.0 + 1e-9, "{}", r.efficiency);
    let mut src = String::from(".kernel chain\nmov.f32 r1, 1.0\nmov.f32 r2, 0.5\n");
    for _ in 0..200 {
        src.push_str("fma.rn.f32 r1, r1, r2, r2\n");
    }
    let k = Gpu::assemble(&src).unwrap();
    let s = g.launch(&k, [8, 1, 1], [256, 1, 1], &[]).unwrap();
    assert_eq!(s.flops.fp32, 2 * 200 * 8 * 256);
    assert_eq!(s.roofline.bound, "compute");
    assert_eq!(s.mem_bytes.dram, 0);
    let peak = compute_peak(&g.cfg);
    assert_eq!(s.roofline.peak_ops_per_cycle, peak);
    // A kernel with neither arithmetic nor DRAM traffic is bound by nothing.
    let k = Gpu::assemble(".kernel nop\nmov r0, 1\n").unwrap();
    assert_eq!(g.launch(&k, [1, 1, 1], [32, 1, 1], &[]).unwrap().roofline.bound, "none");
}

fn compute_peak(cfg: &GpuConfig) -> f64 {
    (cfg.num_sms * cfg.alu.units * cfg.alu.lanes * 2) as f64
}

// ---------------------------------------------------------------------------
// Relaxed memory model
// ---------------------------------------------------------------------------

fn message_passing(model: MemoryModel, fence: bool) -> (u32, u32, LaunchStats) {
    let mut cfg = preset("edu-small").unwrap();
    cfg.memory_model = model;
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(example!("message_passing.simt")).unwrap();
    let (msg, flag, out) = (g.alloc(4), g.alloc(4), g.alloc(8));
    let s = g.launch(&k, [2, 1, 1], [32, 1, 1], &[msg as u32, flag as u32, out as u32, fence as u32]).unwrap();
    let o = g.read_u32s(out, 2);
    (o[0], o[1], s)
}

/// The teaching example: without a fence the consumer reads its stale L1
/// copy under the relaxed model; with one, or under the coherent model, it
/// reads the message. The outcome is deterministic.
#[test]
fn relaxed_model_message_passing_needs_a_fence() {
    let (got, early, s) = message_passing(MemoryModel::Relaxed, false);
    assert_eq!((got, early), (0, 0), "stale read without a fence");
    assert_eq!(s.stale_loads, 1);
    assert_eq!(s.memory_model, "relaxed");
    let (got, _, s) = message_passing(MemoryModel::Relaxed, true);
    assert_eq!(got, 42, "the fence invalidates the L1");
    assert_eq!(s.stale_loads, 0);
    for fence in [false, true] {
        let (got, _, s) = message_passing(MemoryModel::Coherent, fence);
        assert_eq!(got, 42);
        assert_eq!(s.stale_loads, 0);
    }
    // Deterministic, on any number of host threads.
    let a = message_passing(MemoryModel::Relaxed, false).2;
    let mut cfg = preset("edu-small").unwrap();
    cfg.memory_model = MemoryModel::Relaxed;
    cfg.host_threads = 4;
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(example!("message_passing.simt")).unwrap();
    let (msg, flag, out) = (g.alloc(4), g.alloc(4), g.alloc(8));
    let b = g.launch(&k, [2, 1, 1], [32, 1, 1], &[msg as u32, flag as u32, out as u32, 0]).unwrap();
    assert_eq!(a, b);
}

/// Program order on one CU holds under the relaxed model: a thread reads
/// its own store before it reaches the L2, an atomic follows the CU's
/// earlier stores, and an acquire load reads at the L2.
#[test]
fn relaxed_model_keeps_single_cu_order() {
    let k = Gpu::assemble(
        ".kernel own\nld.arg r0, [0]\nld.arg r1, [1]\nmov r2, %lid.x\nshl r3, r2, 2\nadd r4, r0, r3\n\
         ld.global.u32 r5, [r4]\nadd r5, r5, 7\nst.global.u32 [r4], r5\nld.global.u32 r6, [r4]\n\
         atom.global.add.u32 r7, [r4], 1\nld.global.acquire.u32 r8, [r4]\nadd r9, r1, r3\n\
         st.global.u32 [r9], r6\nst.release.global.u32 [r9+256], r7\nst.global.u32 [r9+512], r8\n",
    )
    .unwrap();
    let mut cfg = preset("edu-small").unwrap();
    cfg.memory_model = MemoryModel::Relaxed;
    let mut g = Gpu::new(cfg).unwrap();
    let (a, o) = (g.alloc(256), g.alloc(768));
    g.write_u32s(a, &(0..64).collect::<Vec<u32>>());
    let s = g.launch(&k, [1, 1, 1], [64, 1, 1], &[a as u32, o as u32]).unwrap();
    let out = g.read_u32s(o, 192);
    for t in 0..64u32 {
        assert_eq!(out[t as usize], t + 7, "own store");
        assert_eq!(out[64 + t as usize], t + 7, "atomic after the store");
        assert_eq!(out[128 + t as usize], t + 8, "acquire load");
    }
    assert_eq!(g.read_u32s(a, 64), (0..64).map(|t| t + 8).collect::<Vec<u32>>());
    assert_eq!(s.stale_loads, 0);
}

/// SG reductions and scans over the active lanes, on full and partial SGs
/// and under every execution model.
#[test]
fn sg_reductions_and_scans_match_references() {
    let ops = [
        "sgreduce.add.s32",
        "sgreduce.min.s32",
        "sgreduce.max.u32",
        "sgscan.add.u32",
        "sgscan.excl.add.s32",
        "sgscan.excl.min.s32",
        "sgscan.max.s32",
        "sgreduce.add.f32",
        "sgscan.excl.max.f32",
    ];
    let mut src = String::from(".kernel sg\nld.arg r0, [0]\nld.arg r1, [1]\nmov r2, %lid.x\nshl r3, r2, 2\nadd r4, r0, r3\nld.global.u32 r5, [r4]\ncvt.rn.f32.s32 r6, r5\n");
    for (i, op) in ops.iter().enumerate() {
        let a = if op.ends_with("f32") { "r6" } else { "r5" };
        src.push_str(&format!(
            "{op} r7, {a}\nmul.u32 r8, r2, {}\nadd r8, r8, r1\nst.global.u32 [r8+{}], r7\n",
            4 * ops.len(),
            4 * i
        ));
    }
    let k = Gpu::assemble(&src).unwrap();
    let n = 40usize; // two SGs of 32: the second has 8 lanes
    let mut seed = 5u64;
    let vals: Vec<i32> = (0..n).map(|_| (rng(&mut seed) % 2001) as i32 - 1000).collect();
    for exec in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.exec_model = exec;
        let mut g = Gpu::new(cfg).unwrap();
        let (a, o) = (g.alloc(4 * n as u64), g.alloc(4 * (n * ops.len()) as u64));
        g.write_i32s(a, &vals);
        g.launch(&k, [1, 1, 1], [n as u32, 1, 1], &[a as u32, o as u32]).unwrap();
        let out = g.read_u32s(o, n * ops.len());
        for t in 0..n {
            let sg = &vals[t / 32 * 32..(t / 32 * 32 + 32).min(n)];
            let me = t % 32;
            let o = &out[t * ops.len()..(t + 1) * ops.len()];
            let sum: i32 = sg.iter().sum();
            assert_eq!(o[0] as i32, sum, "{exec:?} reduce add");
            assert_eq!(o[1] as i32, *sg.iter().min().unwrap());
            assert_eq!(o[2], sg.iter().map(|&v| v as u32).max().unwrap());
            assert_eq!(o[3], sg[..=me].iter().fold(0u32, |a, &v| a.wrapping_add(v as u32)));
            assert_eq!(o[4] as i32, sg[..me].iter().sum::<i32>());
            assert_eq!(o[5] as i32, sg[..me].iter().copied().min().unwrap_or(i32::MAX));
            assert_eq!(o[6] as i32, *sg[..=me].iter().max().unwrap());
            let fsum = sg.iter().fold(None, |a: Option<f32>, &v| Some(a.map_or(v as f32, |a| a + v as f32))).unwrap();
            assert_eq!(f32::from_bits(o[7]), fsum);
            let fmax = sg[..me].iter().map(|&v| v as f32).fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(f32::from_bits(o[8]), fmax, "{exec:?} t {t}");
        }
    }
}

/// The listing of the new instructions assembles back to the same code.
#[test]
fn new_instructions_round_trip_through_the_listing() {
    let src = ".kernel all
        ld.global.v4.f32 {r0..r3}, [r8+16]
        st.local.v2.b32 [r9], {r4, r5}
        ld.global.cg.u32 r6, [r8]
        ld.global.acquire.u32 r6, [r8]
        st.global.release.u32 [r8], r6
        ld.global.f16 r7, [r8]
        atom.noret.global.add.f32 [r8], r7
        popcount.b32 r10, r11
        bfe.s32 r10, r11, 4, r12
        bfi.b32 r10, r11, r12, 8, 4
        perm.b32 r10, r11, r12, 0x3210
        dot4.s32.s8 r10, r11, r12, r13
        fma.f16x2 r10, r11, r12, r13
        mov.bf16x2 r14, 0x3f803f80
        cvt.rz.bf16x2.f32 r10, r11, r12
        cvt.f32.f16 r10, r11
        sgshuffle.down.b32 r10, r11, 1, 16
        sgscan.excl.max.s32 r10, r11
        sgreduce.add.f32 r10, r11
        tmac.m16n16k16.f32.f16 {r16..r23}, {r24..r27}, {r28..r31}, {r16..r23}
        barrier.wait 3, 64
        barrier.arrive 3, 64
        barrier.wait
        fence.dev
    ";
    let k = Gpu::assemble(src).unwrap();
    let d = k.disasm();
    let body: String = d
        .lines()
        .skip(2)
        .map(|l| {
            let l = l.trim().split("//").next().unwrap().trim();
            let mut it = l.splitn(2, char::is_whitespace);
            let first = it.next().unwrap_or("");
            if !first.is_empty() && first.chars().all(|c| c.is_ascii_digit()) {
                it.next().unwrap_or("").trim().to_string()
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let k2 = Gpu::assemble(&format!(".kernel all\n{body}")).unwrap_or_else(|e| panic!("{e}\n{d}"));
    assert_eq!(k.instrs.len(), k2.instrs.len());
    for (a, b) in k.instrs.iter().zip(&k2.instrs) {
        assert_eq!(
            (a.op, a.dst, a.srcs, a.ty, a.src_ty, a.rnd, a.flags),
            (b.op, b.dst, b.srcs, b.ty, b.src_ty, b.rnd, b.flags),
            "{}",
            a.mnemonic
        );
    }
    assert!(d.contains("{r16..r23}") && d.contains("{r4, r5}"), "{d}");
    // regs_used counts every register of a vector operand.
    assert_eq!(k.regs_used, 32);
}

/// Event skipping and parallel host threads give the same statistics, the
/// per-instruction profile included, for the matrix unit, vector accesses,
/// named barriers and the relaxed memory model.
#[test]
fn fast_paths_do_not_change_the_new_features() {
    type Setup = fn(&mut Gpu) -> Vec<u32>;
    let mm: Setup = |g| {
        let (a, b, c) = (g.alloc(2 * 64 * 64), g.alloc(2 * 64 * 64), g.alloc(4 * 64 * 64));
        let ones: Vec<u32> = vec![0x3c00_3c00; 64 * 32];
        g.write_u32s(a, &ones);
        g.write_u32s(b, &ones);
        vec![a as u32, b as u32, c as u32, 64]
    };
    let mp: Setup = |g| {
        let (m, f, o) = (g.alloc(4), g.alloc(4), g.alloc(8));
        vec![m as u32, f as u32, o as u32, 0]
    };
    type Case<'a> = (&'a str, &'a str, [u32; 3], [u32; 3], Setup, &'a [ExecModel]);
    let cases: [Case; 2] = [
        (
            "matmul_matrix_unit",
            example!("matmul_matrix_unit.simt"),
            [4, 4, 1],
            [32, 1, 1],
            mm,
            &[ExecModel::Simt, ExecModel::Its],
        ),
        (
            "message_passing",
            example!("message_passing.simt"),
            [2, 1, 1],
            [32, 1, 1],
            mp,
            &[ExecModel::Simt, ExecModel::Its, ExecModel::Mimd],
        ),
    ];
    for (name, src, grid, block, setup, models) in cases {
        let k = Gpu::assemble(src).unwrap();
        for &model in models {
            for memory_model in [MemoryModel::Coherent, MemoryModel::Relaxed] {
                let mut reference: Option<LaunchStats> = None;
                for (no_skip, threads) in [(true, 1), (false, 1), (false, 4)] {
                    let mut cfg = preset("edu-small").unwrap();
                    cfg.exec_model = model;
                    cfg.memory_model = memory_model;
                    cfg.timeline_interval = 50;
                    cfg.host_threads = threads;
                    let mut g = Gpu::new(cfg.clone()).unwrap();
                    let params = setup(&mut g);
                    let eff = cfg.effective();
                    let mut e = sm::Engine::new(&eff, &k, &params, grid, block, &mut g.mem, &g.allocations).unwrap();
                    e.set_logical_warp(cfg.warp_size);
                    e.no_skip = no_skip;
                    let s = e.run().unwrap();
                    match &reference {
                        None => reference = Some(s),
                        Some(r) => {
                            assert!(r == &s, "{name} {model:?} {memory_model:?} no_skip={no_skip} threads={threads}")
                        }
                    }
                }
            }
        }
    }
}

/// Under the relaxed model an L1 fill made while the CU's own store to the
/// line is still in flight includes that store: a later L1 hit (the same
/// thread, or another SG of the WG after `barrier.wait`) reads the stored
/// value, as under the coherent model.
#[test]
fn relaxed_model_fill_sees_own_pending_stores() {
    let own = Gpu::assemble(
        ".kernel own_store
    ld.arg r0, [0]
    ld.arg r1, [1]
    mov r2, %lid.x
    cmp.ne.u32 p0, r2, 0
    @p0 exit
    st.global.u32 [r0], 5
    ld.global.u32 r3, [r0]
    st.global.u32 [r1], r3
    mov r6, 0
SPIN:
    add r6, r6, 1
    cmp.lt.u32 p1, r6, 300
    @p1 bra SPIN
    ld.global.u32 r4, [r0]
    st.global.u32 [r1+4], r4
",
    )
    .unwrap();
    let wg = Gpu::assemble(
        ".kernel wg_stale
    ld.arg r0, [0]
    ld.arg r1, [1]
    mov r2, %lid.x
    cmp.eq.u32 p0, r2, 0
    @p0 st.global.u32 [r0], 7
    barrier.wait
    cmp.ne.u32 p1, r2, 32
    @p1 exit
    ld.global.u32 r3, [r0]
    st.global.u32 [r1], r3
    mov r6, 0
SPIN:
    add r6, r6, 1
    cmp.lt.u32 p2, r6, 300
    @p2 bra SPIN
    ld.global.u32 r4, [r0]
    st.global.u32 [r1+4], r4
",
    )
    .unwrap();
    for model in [MemoryModel::Coherent, MemoryModel::Relaxed] {
        for (k, threads, want) in [(&own, 1, [5, 5]), (&wg, 64, [7, 7])] {
            let mut cfg = preset("edu-small").unwrap();
            cfg.memory_model = model;
            let mut g = Gpu::new(cfg).unwrap();
            let (x, out) = (g.alloc(4), g.alloc(8));
            let s = g.launch(k, [1, 1, 1], [threads, 1, 1], &[x as u32, out as u32]).unwrap();
            assert_eq!(g.read_u32s(out, 2), want, "{model:?} {}", k.name);
            assert_eq!(s.stale_loads, 0);
        }
    }
}

/// `%gid.{x,y,z}` is `%wgid * %wgsize + %lid` in each dimension, under every
/// execution model, and a kernel using it computes what the usual idiom does.
#[test]
fn global_index_special_register() {
    let src = "ld.arg r0, [0]\n\
               mov r1, %gid.x\nmov r2, %gid.y\nmov r3, %gid.z\n\
               mov r4, %wgid.y\nmov r5, %wgsize.y\nmov r6, %lid.y\nmad.u32 r7, r4, r5, r6\n\
               mov r4, %wgid.x\nmov r5, %wgsize.x\nmov r6, %lid.x\nmad.u32 r8, r4, r5, r6\n\
               mov r4, %wgid.z\nmov r5, %wgsize.z\nmov r6, %lid.z\nmad.u32 r9, r4, r5, r6\n\
               mul.u32 r10, r3, 16\nadd r10, r10, r2\nmul.u32 r10, r10, 16\nadd r10, r10, r1\n\
               mul.u32 r10, r10, 24\nadd r10, r10, r0\n\
               st.global.u32 [r10], r1\nst.global.u32 [r10+4], r2\nst.global.u32 [r10+8], r3\n\
               st.global.u32 [r10+12], r8\nst.global.u32 [r10+16], r7\nst.global.u32 [r10+20], r9\n";
    let k = Gpu::assemble(src).unwrap();
    assert!(k.disasm().contains("mov r1, %gid.x"), "{}", k.disasm());
    for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut cfg = preset("edu-small").unwrap();
        cfg.exec_model = model;
        let mut g = Gpu::new(cfg).unwrap();
        let o = g.alloc(16 * 16 * 2 * 24);
        g.launch(&k, [2, 4, 2], [8, 4, 1], &[o as u32]).unwrap();
        let v = g.read_u32s(o, 16 * 16 * 2 * 6);
        for t in v.chunks(6) {
            assert_eq!(&t[..3], &t[3..], "{model:?}");
        }
        assert_eq!(v[6 * (16 * 16 + 3 * 16 + 5)..][..3], [5, 3, 1], "{model:?}");
    }
}

/// The reduction examples give the exact sum for any SG size (powers of two
/// or not) and any WG size (partial SGs, WGs that are not a power of two),
/// under every execution model.
#[test]
fn example_reductions_any_sg_and_wg_size() {
    let n = 1000u32;
    let data: Vec<u32> = (1..=n).collect();
    let want: u32 = data.iter().sum();
    for (name, src, max_wg) in [
        ("sg_shuffle_reduce", example!("sg_shuffle_reduce.simt"), 255),
        ("reduce_shared", example!("reduce_shared.simt"), 255),
    ] {
        let k = Gpu::assemble(src).unwrap();
        for ws in [8, 24, 32, 48, 64] {
            for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
                for wg in [256, 100, 33, 96, 1, max_wg] {
                    let mut cfg = preset("edu-small").unwrap();
                    cfg.warp_size = ws;
                    cfg.exec_model = model;
                    let mut g = Gpu::new(cfg).unwrap();
                    let (a, out) = (g.alloc(4 * n as u64), g.alloc(4));
                    g.write_u32s(a, &data);
                    g.write_u32s(out, &[0]);
                    g.launch(&k, [n.div_ceil(wg), 1, 1], [wg, 1, 1], &[a as u32, out as u32, n]).unwrap();
                    assert_eq!(g.read_u32s(out, 1)[0], want, "{name}: SG {ws}, WG {wg}, {model:?}");
                }
            }
        }
    }
}
