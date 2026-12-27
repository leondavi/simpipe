//! SG slots reused by a later WG while the WG that freed them still runs.
//!
//! An SG (or a MIMD thread) that exits early frees its slot at once, and a
//! WG dispatched after that may take the slot while the first WG goes on
//! to a barrier or a WG collective. Completing that barrier or collective
//! must release (and give results to) the SGs of its own WG only.

use super::*;

const MODELS: [ExecModel; 3] = [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd];

fn tiny(model: ExecModel, cus: u32) -> GpuConfig {
    let mut c = config::preset("edu-tiny").unwrap();
    c.exec_model = model;
    c.num_sms = cus;
    c
}

fn run(c: GpuConfig, src: &str, grid: [u32; 3], block: [u32; 3], words: usize) -> Vec<u32> {
    let mut g = Gpu::new(c).unwrap();
    let k = Gpu::assemble(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let out = g.alloc(4 * words as u64);
    g.launch(&k, grid, block, &[out as u32]).unwrap_or_else(|e| panic!("{e}\n{src}"));
    g.read_u32s(out, words)
}

/// WGs 0-3 lose their last SG at once; WG 4 is dispatched into one of the
/// freed slots while WG 0 still waits at its barrier. Every thread reads
/// the local-memory word of the thread 24 places on (written before the
/// barrier); exited threads write nothing.
#[test]
fn a_barrier_releases_only_the_sgs_of_its_wg() {
    let src = include_str!("testdata/slot_reuse_barrier.simt");
    let want: Vec<u32> = (0..5 * 64u32)
        .map(|g| {
            let (wg, tid) = (g / 64, g % 64);
            let gone = |t: u32| wg < 4 && t >= 56;
            let src = (tid + 24) % 64;
            if gone(tid) || gone(src) {
                0
            } else {
                1000 + src
            }
        })
        .collect();
    for m in MODELS {
        assert_eq!(run(tiny(m, 1), src, [5, 1, 1], [64, 1, 1], 320), want, "{m:?}");
    }
}

/// The same with a WG collective: WG 4 sums its own 64 contributions, not
/// those of WG 0.
#[test]
fn a_wg_collective_delivers_only_to_its_wg() {
    let src = include_str!("testdata/slot_reuse_collective.simt");
    let want: Vec<u32> = (0..5 * 64u32)
        .map(|g| {
            let (wg, tid) = (g / 64, g % 64);
            match wg {
                _ if wg < 4 && tid >= 56 => 0,
                4 => 64 * 4001,
                _ => 56 * (wg * 1000 + 1),
            }
        })
        .collect();
    for m in MODELS {
        assert_eq!(run(tiny(m, 1), src, [5, 1, 1], [64, 1, 1], 320), want, "{m:?}");
    }
}

/// A tiled transpose whose bounds check exits before the barrier (W = 50,
/// H = 203: partial tiles on both edges, more WGs than fit at once).
#[test]
fn a_transpose_with_bounds_check_exits_is_exact() {
    let src = include_str!("testdata/slot_reuse_transpose.simt");
    let (w, h) = (50u32, 203u32);
    let input: Vec<u32> = (0..w * h).map(|i| i.wrapping_mul(2654435761) >> 7).collect();
    let want: Vec<u32> = (0..w * h)
        .map(|o| {
            let (c, r) = (o / h, o % h);
            input[(r * w + (c ^ 1)) as usize]
        })
        .collect();
    let k = Gpu::assemble(src).unwrap();
    for m in MODELS {
        let mut c = config::preset("edu-small").unwrap();
        c.exec_model = m;
        let mut g = Gpu::new(c).unwrap();
        let (a, o) = (g.alloc(4 * input.len() as u64), g.alloc(4 * input.len() as u64));
        g.write_u32s(a, &input);
        g.launch(&k, [w.div_ceil(16), h.div_ceil(16), 1], [16, 16, 1], &[a as u32, o as u32, w, h]).unwrap();
        assert_eq!(g.read_u32s(o, input.len()), want, "{m:?}");
    }
}

/// Random structured kernels: arithmetic, if/else, data-dependent loops,
/// skew loops that make SGs of different WGs finish at different times,
/// whole SGs and single threads that exit early, local-memory exchanges
/// between barriers and WG reductions, all at the top level so that every
/// live thread reaches every barrier. With 12 WGs on one CU (4 at a time)
/// slots are reused all the time; the results must equal those of a GPU
/// where every WG has a CU of its own, under every execution model.
#[test]
fn random_kernels_with_early_exits_and_slot_reuse_agree() {
    struct Rng(u32);
    impl Rng {
        fn next(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }
    let alu = |r: &mut Rng| -> String {
        match r.next(6) {
            0 => format!("add r20, r20, {}\n", r.next(1000) + 1),
            1 => "xor r20, r20, r15\n".to_string(),
            2 => format!("mul.lo.u32 r20, r20, {}\n", 2 * r.next(500) + 1),
            3 => format!("shr r21, r20, {}\nxor r20, r20, r21\n", r.next(31) + 1),
            4 => "add r20, r20, r5\n".to_string(),
            _ => format!("mad.lo.u32 r20, r20, 7, {}\n", r.next(100)),
        }
    };
    let mut failures = vec![];
    for seed in 1..=24u32 {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9) | 1);
        let mut body = String::new();
        let mut exits = String::new();
        let mut lab = 0;
        for _ in 0..8 + r.next(8) {
            lab += 1;
            match r.next(8) {
                0 | 1 => body.push_str(&alu(&mut r)),
                2 => {
                    let a = alu(&mut r);
                    let b = alu(&mut r);
                    body.push_str(&format!(
                        "and r21, r20, {}\nsetp.eq.u32 p0, r21, 0\n@p0 bra T{lab}\n{a}bra J{lab}\nT{lab}:\n{b}J{lab}:\n",
                        1 << r.next(4)
                    ));
                }
                3 => {
                    let a = alu(&mut r);
                    body.push_str(&format!(
                        "and r22, r20, 3\nL{lab}:\nsetp.eq.u32 p0, r22, 0\n@p0 bra D{lab}\n{a}sub r22, r22, 1\nbra L{lab}\nD{lab}:\n"
                    ));
                }
                4 => {
                    // Skew: SG s of WG b spins ((b * k1 + s * k2) mod 8) * 40 times.
                    let (k1, k2) = (r.next(7) + 1, r.next(7) + 1);
                    body.push_str(&format!(
                        "mul.lo.u32 r22, r5, {k1}\nmad.lo.u32 r22, r6, {k2}, r22\nand r22, r22, 7\nmul.lo.u32 r22, r22, 40\n\
                         S{lab}:\nsetp.eq.u32 p0, r22, 0\n@p0 bra E{lab}\nsub r22, r22, 1\nbra S{lab}\nE{lab}:\n"
                    ));
                }
                5 => {
                    // An early exit: a whole SG of some WGs, or single threads.
                    let cond = if r.next(2) == 0 {
                        format!("add r21, r5, r6\nand r21, r21, 7\nsetp.eq.u32 p1, r21, {}\n", r.next(8))
                    } else {
                        format!("and r21, r20, 15\nsetp.eq.u32 p1, r21, {}\n", r.next(16))
                    };
                    body.push_str(&format!("{cond}@p1 bra X{lab}\n"));
                    exits.push_str(&format!("X{lab}:\nst.global.u32 [r2], r20\nexit\n"));
                }
                6 => body.push_str(&format!(
                    "st.shared.u32 [r16], r20\nbar.sync\nadd r17, r15, {}\nrem.u32 r17, r17, r14\nshl r17, r17, 2\n\
                     ld.shared.u32 r21, [r17]\nbar.sync\nadd r20, r20, r21\n",
                    r.next(64)
                )),
                _ => body.push_str("wgreduce.add.u32 r21, r20\nxor r20, r20, r21\n"),
            }
        }
        let src = format!(
            ".kernel rk\n.shared 512\nld.param r1, [0]\nmov r15, %tid.x\nmov r14, %ntid.x\nmov r5, %ctaid.x\n\
             mad.lo.u32 r13, r5, r14, r15\nshr r6, r15, 3\nshl r16, r15, 2\nshl r2, r13, 2\nadd r2, r2, r1\n\
             mul.lo.u32 r20, r13, 2654435761\nadd r20, r20, {seed}\n{body}st.global.u32 [r2], r20\nexit\n{exits}"
        );
        let (grid, block) = ([12, 1, 1], [64, 1, 1]);
        let want = run(tiny(ExecModel::Simt, 12), &src, grid, block, 12 * 64);
        for m in MODELS {
            if run(tiny(m, 1), &src, grid, block, 12 * 64) != want {
                failures.push(format!("seed {seed} {m:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
