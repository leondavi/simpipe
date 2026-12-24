//! The OpenCL C benchmark suite in `examples/gpu/opencl/suite`.
//!
//! Every kernel runs on synthetic inputs (a fixed-seed xorshift, no data
//! files) and is checked against a CPU reference. Integer kernels must match
//! exactly. The float kernels use `fma` explicitly where they multiply and
//! add, and the references below repeat the same operations in the same
//! order (`f32::mul_add` is a fused multiply-add too), so float results are
//! compared bit for bit as well.
//!
//! The tests need a SPIR-V capable clang (`pip install ziglang`, or set
//! `SIMPIPE_CLANG`); without one they are skipped with a message.

use simpipe_core::gpu::{opencl, Gpu, Kernel, LaunchStats};

const SUITE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/opencl/suite");

fn have_compiler() -> bool {
    if opencl::compiler_available() {
        true
    } else {
        eprintln!("skipping OpenCL suite test: no SPIR-V capable clang (pip install ziglang or set SIMPIPE_CLANG)");
        false
    }
}

fn kernel(file: &str, name: &str) -> Kernel {
    match Kernel::from_file(&format!("{SUITE}/{file}"), Some(name)) {
        Ok((k, _)) => k,
        Err(e) => panic!("{file} ({name}): {e}"),
    }
}

/// Marsaglia's 32-bit xorshift: deterministic inputs on every platform.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed | 1)
    }

    fn next(&mut self) -> u32 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.0 = s;
        s
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    /// A float in [-scale, scale) with 24 significant bits; exact in f32
    /// when `scale` is a power of two.
    fn sym(&mut self, scale: f32) -> f32 {
        ((self.next() >> 8) as i32 - (1 << 23)) as f32 * (scale / 8_388_608.0)
    }
}

/// Totals over all launches of one benchmark.
#[derive(Default, Debug)]
struct Totals {
    launches: u32,
    cycles: u64,
    warp_insts: u64,
    l2_accesses: u64,
    l2_hits: u64,
    dram_bytes: u64,
}

impl Totals {
    fn ipc(&self) -> f64 {
        self.warp_insts as f64 / self.cycles.max(1) as f64
    }

    fn l2_hit_rate(&self) -> f64 {
        self.l2_hits as f64 / self.l2_accesses.max(1) as f64
    }
}

/// A device plus the running totals of its launches.
struct Dev {
    g: Gpu,
    t: Totals,
}

impl Dev {
    fn new(preset: &str) -> Self {
        Dev { g: Gpu::from_preset(preset).unwrap(), t: Totals::default() }
    }

    fn zeros(&mut self, n: usize) -> u64 {
        self.g.alloc(4 * n.max(1) as u64)
    }

    fn f32s(&mut self, v: &[f32]) -> u64 {
        let p = self.zeros(v.len());
        self.g.write_f32s(p, v);
        p
    }

    fn i32s(&mut self, v: &[i32]) -> u64 {
        let p = self.zeros(v.len());
        self.g.write_i32s(p, v);
        p
    }

    fn u32s(&mut self, v: &[u32]) -> u64 {
        let p = self.zeros(v.len());
        self.g.write_u32s(p, v);
        p
    }

    fn launch(&mut self, k: &Kernel, grid: [u32; 3], block: [u32; 3], params: &[u32]) -> LaunchStats {
        let st = self.g.launch(k, grid, block, params).unwrap_or_else(|e| panic!("{}: {e}", k.name));
        self.t.launches += 1;
        self.t.cycles += st.cycles;
        self.t.warp_insts += st.warp_insts;
        self.t.l2_accesses += st.l2.accesses;
        self.t.l2_hits += st.l2.hits;
        self.t.dram_bytes += st.dram.bytes;
        st
    }
}

fn a(p: u64) -> u32 {
    p as u32
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: got {g}, want {w}");
    }
}

/// A random directed graph in CSR form: every vertex has 1 to `max_deg`
/// out-edges to random vertices.
fn random_csr(rng: &mut Rng, n: usize, max_deg: u32) -> (Vec<i32>, Vec<i32>) {
    let mut row_ptr = vec![0i32];
    let mut col = Vec::new();
    for _ in 0..n {
        let deg = 1 + rng.below(max_deg);
        for _ in 0..deg {
            col.push(rng.below(n as u32) as i32);
        }
        row_ptr.push(col.len() as i32);
    }
    (row_ptr, col)
}

// ---------------------------------------------------------------- BFS

fn bfs(preset: &str) -> Totals {
    let k = kernel("bfs.cl", "bfs_level");
    let n = 2048usize;
    let mut rng = Rng::new(0xBF5);
    let (row_ptr, col) = random_csr(&mut rng, n, 8);
    let mut level0 = vec![-1i32; n];
    level0[0] = 0;

    let mut d = Dev::new(preset);
    let (pr, pc, pl, pch) = (d.i32s(&row_ptr), d.i32s(&col), d.i32s(&level0), d.zeros(1));
    let wg = 128u32;
    let mut depth = 0;
    loop {
        d.g.write_i32s(pch, &[0]);
        d.launch(&k, [(n as u32).div_ceil(wg), 1, 1], [wg, 1, 1], &[a(pr), a(pc), a(pl), a(pch), n as u32, depth]);
        if d.g.read_i32s(pch, 1)[0] == 0 {
            break;
        }
        depth += 1;
        assert!(depth as usize <= n, "BFS does not terminate");
    }
    let got = d.g.read_i32s(pl, n);

    let mut want = level0;
    let mut queue = std::collections::VecDeque::from([0usize]);
    while let Some(v) = queue.pop_front() {
        for e in row_ptr[v]..row_ptr[v + 1] {
            let u = col[e as usize] as usize;
            if want[u] == -1 {
                want[u] = want[v] + 1;
                queue.push_back(u);
            }
        }
    }
    assert_eq!(got, want, "BFS levels");
    assert!(want.iter().filter(|&&l| l >= 0).count() > n / 2, "most of the graph is reachable");
    d.t
}

// ---------------------------------------------------------- 2-D stencil

fn stencil2d(preset: &str) -> Totals {
    let k = kernel("stencil2d.cl", "stencil2d");
    let (w, h, steps) = (64usize, 48usize, 4);
    let alpha = 0.125f32;
    let mut rng = Rng::new(0x57E);
    let grid0: Vec<f32> = (0..w * h).map(|_| rng.sym(64.0)).collect();

    let mut d = Dev::new(preset);
    let mut bufs = [d.f32s(&grid0), d.zeros(w * h)];
    let launch_grid = [(w as u32).div_ceil(16), (h as u32).div_ceil(8), 1];
    for _ in 0..steps {
        d.launch(&k, launch_grid, [16, 8, 1], &[a(bufs[0]), a(bufs[1]), w as u32, h as u32, f(alpha)]);
        bufs.swap(0, 1);
    }
    let got = d.g.read_f32s(bufs[0], w * h);

    let mut cur = grid0;
    for _ in 0..steps {
        let mut next = cur.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let c = y * w + x;
                let v = cur[c];
                let sum = ((cur[c - w] + cur[c + w]) + cur[c - 1]) + cur[c + 1];
                let lap = sum - 4.0 * v;
                next[c] = alpha.mul_add(lap, v);
            }
        }
        cur = next;
    }
    assert_bits(&got, &cur, "stencil");
    d.t
}

// --------------------------------------------------------------- k-means

fn kmeans(preset: &str) -> Totals {
    let kern = kernel("kmeans.cl", "kmeans_assign");
    let (n, k, dims) = (2048usize, 8usize, 4usize);
    let mut rng = Rng::new(0xC3A5);
    let points: Vec<f32> = (0..dims * n).map(|_| rng.sym(16.0)).collect(); // feature-major
    let cents: Vec<f32> = (0..k * dims).map(|_| rng.sym(16.0)).collect();

    let mut d = Dev::new(preset);
    let (pp, pc, pa) = (d.f32s(&points), d.f32s(&cents), d.zeros(n));
    let wg = 128u32;
    d.launch(
        &kern,
        [(n as u32).div_ceil(wg), 1, 1],
        [wg, 1, 1],
        &[a(pp), a(pc), a(pa), n as u32, k as u32, dims as u32],
    );
    let got = d.g.read_i32s(pa, n);

    let want: Vec<i32> = (0..n)
        .map(|i| {
            let (mut best, mut best_dist) = (0, 0.0f32);
            for c in 0..k {
                let mut dist = 0.0f32;
                for j in 0..dims {
                    let diff = points[j * n + i] - cents[c * dims + j];
                    dist = diff.mul_add(diff, dist);
                }
                if c == 0 || dist < best_dist {
                    best_dist = dist;
                    best = c as i32;
                }
            }
            best
        })
        .collect();
    assert_eq!(got, want, "k-means assignment");
    d.t
}

// ------------------------------------------------------------- histogram

fn histogram(preset: &str) -> Totals {
    let k = kernel("histogram.cl", "histogram_local");
    let n = 16384usize;
    let mut rng = Rng::new(0x4157);
    // Skewed data: a quarter of the values fall into the 16 lowest bins.
    let data: Vec<u32> = (0..n)
        .map(|_| {
            let r = rng.next();
            if r >> 30 == 0 {
                r & 0xFFFF_FF0F
            } else {
                r
            }
        })
        .collect();

    let mut d = Dev::new(preset);
    let (pd, pb) = (d.u32s(&data), d.zeros(256));
    d.launch(&k, [8, 1, 1], [128, 1, 1], &[a(pd), a(pb), n as u32]);
    let got = d.g.read_u32s(pb, 256);

    let mut want = vec![0u32; 256];
    for v in &data {
        want[(v & 255) as usize] += 1;
    }
    assert_eq!(got, want, "histogram");
    d.t
}

// ----------------------------------------------------------- prefix sum

fn scan(preset: &str) -> Totals {
    let k_block = kernel("scan.cl", "scan_block");
    let k_add = kernel("scan.cl", "scan_add");
    let n = 10_000usize;
    let elems = 256usize;
    let nb = n.div_ceil(elems);
    let mut rng = Rng::new(0x5CA);
    let input: Vec<u32> = (0..n).map(|_| rng.next() >> 4).collect(); // wraps around

    let mut d = Dev::new(preset);
    let (pin, pout, psums, poffs, ptotal) = (d.u32s(&input), d.zeros(n), d.zeros(nb), d.zeros(nb), d.zeros(1));
    let blk = [128, 1, 1];
    d.launch(&k_block, [nb as u32, 1, 1], blk, &[a(pin), a(pout), a(psums), n as u32]);
    d.launch(&k_block, [1, 1, 1], blk, &[a(psums), a(poffs), a(ptotal), nb as u32]);
    d.launch(&k_add, [nb as u32, 1, 1], blk, &[a(pout), a(poffs), n as u32]);
    let got = d.g.read_u32s(pout, n);

    let mut acc = 0u32;
    let want: Vec<u32> = input
        .iter()
        .map(|&v| {
            let r = acc;
            acc = acc.wrapping_add(v);
            r
        })
        .collect();
    assert_eq!(got, want, "exclusive scan");
    assert_eq!(d.g.read_u32s(ptotal, 1)[0], acc, "scan total");
    d.t
}

// ------------------------------------------------------------- CSR SpMV

fn spmv(preset: &str) -> Totals {
    let k_scalar = kernel("spmv_csr.cl", "spmv_scalar");
    let k_vector = kernel("spmv_csr.cl", "spmv_vector");
    let rows = 1024usize;
    let mut rng = Rng::new(0x5F3);
    let mut row_ptr = vec![0i32];
    let mut col = Vec::new();
    for _ in 0..rows {
        for _ in 0..rng.below(24) {
            col.push(rng.below(rows as u32) as i32);
        }
        row_ptr.push(col.len() as i32);
    }
    let val: Vec<f32> = col.iter().map(|_| rng.sym(2.0)).collect();
    let x: Vec<f32> = (0..rows).map(|_| rng.sym(4.0)).collect();

    let mut d = Dev::new(preset);
    let (pr, pc, pv, px) = (d.i32s(&row_ptr), d.i32s(&col), d.f32s(&val), d.f32s(&x));
    let (py1, py2) = (d.zeros(rows), d.zeros(rows));
    let n = rows as u32;
    d.launch(&k_scalar, [n.div_ceil(128), 1, 1], [128, 1, 1], &[a(pr), a(pc), a(pv), a(px), a(py1), n]);
    d.launch(&k_vector, [(n * 8).div_ceil(128), 1, 1], [128, 1, 1], &[a(pr), a(pc), a(pv), a(px), a(py2), n]);

    let range = |r: usize| row_ptr[r] as usize..row_ptr[r + 1] as usize;
    let scalar: Vec<f32> =
        (0..rows).map(|r| range(r).fold(0.0f32, |s, e| val[e].mul_add(x[col[e] as usize], s))).collect();
    let vector: Vec<f32> = (0..rows)
        .map(|r| {
            let mut part = [0.0f32; 8];
            for (e, lane) in range(r).zip((0..8).cycle()) {
                part[lane] = val[e].mul_add(x[col[e] as usize], part[lane]);
            }
            let mut s = 4;
            while s > 0 {
                for l in 0..s {
                    part[l] += part[l + s];
                }
                s /= 2;
            }
            part[0]
        })
        .collect();
    assert_bits(&d.g.read_f32s(py1, rows), &scalar, "spmv_scalar");
    assert_bits(&d.g.read_f32s(py2, rows), &vector, "spmv_vector");
    d.t
}

// --------------------------------------------------------------- n-body

fn nbody(preset: &str) -> Totals {
    let k = kernel("nbody.cl", "nbody_accel");
    let n = 256usize;
    let eps2 = 0.0625f32;
    let mut rng = Rng::new(0xB0D1);
    let pos: [Vec<f32>; 3] = std::array::from_fn(|_| (0..n).map(|_| rng.sym(8.0)).collect());
    let mass: Vec<f32> = (0..n).map(|_| rng.sym(1.0).abs() + 0.5).collect();

    let mut d = Dev::new(preset);
    let pp: Vec<u64> = pos.iter().map(|v| d.f32s(v)).collect();
    let pm = d.f32s(&mass);
    let pa: Vec<u64> = (0..3).map(|_| d.zeros(n)).collect();
    let params = [a(pp[0]), a(pp[1]), a(pp[2]), a(pm), a(pa[0]), a(pa[1]), a(pa[2]), n as u32, f(eps2)];
    d.launch(&k, [n as u32 / 64, 1, 1], [64, 1, 1], &params);

    let mut want = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for i in 0..n {
        let mut acc = [0.0f32; 3];
        for j in 0..n {
            let dv: [f32; 3] = std::array::from_fn(|c| pos[c][j] - pos[c][i]);
            let r2 = dv[0].mul_add(dv[0], dv[1].mul_add(dv[1], dv[2].mul_add(dv[2], eps2)));
            let inv = 1.0 / r2.sqrt();
            let s = mass[j] * ((inv * inv) * inv);
            for c in 0..3 {
                acc[c] = dv[c].mul_add(s, acc[c]);
            }
        }
        for c in 0..3 {
            want[c][i] = acc[c];
        }
    }
    for c in 0..3 {
        assert_bits(&d.g.read_f32s(pa[c], n), &want[c], ["ax", "ay", "az"][c]);
    }
    d.t
}

// ---------------------------------------------------------- dense layer

fn dense_layer(preset: &str) -> Totals {
    let k_fwd = kernel("dense_layer.cl", "dense_forward");
    let k_upd = kernel("dense_layer.cl", "dense_update");
    let (n_in, n_out, batch) = (64usize, 48usize, 8usize);
    let lr = 0.03125f32;
    let mut rng = Rng::new(0xDE5E);
    let x: Vec<f32> = (0..batch * n_in).map(|_| rng.sym(1.0)).collect();
    let wt: Vec<f32> = (0..n_in * n_out).map(|_| rng.sym(0.25)).collect();
    let bias: Vec<f32> = (0..n_out).map(|_| rng.sym(0.5)).collect();
    let dy: Vec<f32> = (0..batch * n_out).map(|_| rng.sym(1.0)).collect();

    let mut d = Dev::new(preset);
    let (px, pw, pb, py, pdy) = (d.f32s(&x), d.f32s(&wt), d.f32s(&bias), d.zeros(batch * n_out), d.f32s(&dy));
    let (ni, no, nb) = (n_in as u32, n_out as u32, batch as u32);
    d.launch(&k_fwd, [no.div_ceil(16), nb.div_ceil(4), 1], [16, 4, 1], &[a(px), a(pw), a(pb), a(py), ni, no, nb]);
    d.launch(
        &k_upd,
        [no.div_ceil(16), (ni + 1).div_ceil(4), 1],
        [16, 4, 1],
        &[a(px), a(py), a(pdy), a(pw), a(pb), ni, no, nb, f(lr)],
    );

    let mut y = vec![0.0f32; batch * n_out];
    for s in 0..batch {
        for o in 0..n_out {
            let acc = (0..n_in).fold(bias[o], |acc, i| x[s * n_in + i].mul_add(wt[i * n_out + o], acc));
            y[s * n_out + o] = if acc > 0.0 { acc } else { 0.0 };
        }
    }
    let mut wt2 = wt.clone();
    let mut bias2 = bias.clone();
    for o in 0..n_out {
        for i in 0..=n_in {
            let mut g = 0.0f32;
            for s in 0..batch {
                let delta = if y[s * n_out + o] > 0.0 { dy[s * n_out + o] } else { 0.0 };
                let xin = if i < n_in { x[s * n_in + i] } else { 1.0 };
                g = delta.mul_add(xin, g);
            }
            if i < n_in {
                wt2[i * n_out + o] = (-lr).mul_add(g, wt[i * n_out + o]);
            } else {
                bias2[o] = (-lr).mul_add(g, bias[o]);
            }
        }
    }
    assert_bits(&d.g.read_f32s(py, batch * n_out), &y, "Y");
    assert_bits(&d.g.read_f32s(pw, n_in * n_out), &wt2, "WT");
    assert_bits(&d.g.read_f32s(pb, n_out), &bias2, "bias");
    assert!(y.contains(&0.0) && y.iter().any(|&v| v > 0.0), "ReLU sees both signs");
    d.t
}

// ------------------------------------------------------ Needleman-Wunsch

fn nw(preset: &str) -> Totals {
    let k = kernel("nw.cl", "nw_tiles");
    let (n, t) = (128usize, 16usize);
    let (mat, mis, gap) = (2i32, -1i32, 2i32);
    let mut rng = Rng::new(0x2A11);
    let sa: Vec<i32> = (0..n).map(|_| rng.below(4) as i32).collect();
    let sb: Vec<i32> = (0..n).map(|_| rng.below(4) as i32).collect();
    let w = n + 1;
    let mut h0 = vec![0i32; w * w];
    for i in 0..w {
        h0[i * w] = -gap * i as i32;
        h0[i] = -gap * i as i32;
    }

    let mut d = Dev::new(preset);
    let (pa, pb, ph) = (d.i32s(&sa), d.i32s(&sb), d.i32s(&h0));
    let nt = (n / t) as u32;
    for diag in 0..2 * nt - 1 {
        let tiles = diag.min(nt - 1) - diag.saturating_sub(nt - 1) + 1;
        d.launch(
            &k,
            [tiles, 1, 1],
            [t as u32, 1, 1],
            &[a(pa), a(pb), a(ph), n as u32, diag, mat as u32, mis as u32, gap as u32],
        );
    }
    let got = d.g.read_i32s(ph, w * w);

    let mut want = h0;
    for i in 1..w {
        for j in 1..w {
            let s = if sa[i - 1] == sb[j - 1] { mat } else { mis };
            want[i * w + j] =
                (want[(i - 1) * w + j - 1] + s).max(want[(i - 1) * w + j] - gap).max(want[i * w + j - 1] - gap);
        }
    }
    assert_eq!(got, want, "Needleman-Wunsch scores");
    d.t
}

// ----------------------------------------------------------------- tests

type Bench = fn(&str) -> Totals;

const BENCHES: [(&str, Bench); 9] = [
    ("bfs", bfs),
    ("stencil2d", stencil2d),
    ("kmeans", kmeans),
    ("histogram", histogram),
    ("scan", scan),
    ("spmv_csr", spmv),
    ("nbody", nbody),
    ("dense_layer", dense_layer),
    ("nw", nw),
];

fn run(name: &str, preset: &str) {
    if !have_compiler() {
        return;
    }
    let bench = BENCHES.iter().find(|b| b.0 == name).unwrap().1;
    let t = bench(preset);
    assert!(t.cycles > 0 && t.warp_insts > 0);
    eprintln!(
        "{name:<12} {preset:<10} launches {:>3}  cycles {:>8}  IPC {:.3}  L2 hit {:5.1}%  DRAM bytes {:>8}  verified",
        t.launches,
        t.cycles,
        t.ipc(),
        100.0 * t.l2_hit_rate(),
        t.dram_bytes
    );
}

#[test]
fn bfs_edu_small() {
    run("bfs", "edu-small");
}

#[test]
fn stencil2d_edu_small() {
    run("stencil2d", "edu-small");
}

#[test]
fn kmeans_edu_small() {
    run("kmeans", "edu-small");
}

#[test]
fn histogram_edu_small() {
    run("histogram", "edu-small");
}

#[test]
fn scan_edu_small() {
    run("scan", "edu-small");
}

#[test]
fn spmv_csr_edu_small() {
    run("spmv_csr", "edu-small");
}

#[test]
fn nbody_edu_small() {
    run("nbody", "edu-small");
}

#[test]
fn dense_layer_edu_small() {
    run("dense_layer", "edu-small");
}

#[test]
fn nw_edu_small() {
    run("nw", "edu-small");
}

#[test]
fn every_kernel_on_edu_tiny() {
    for (name, _) in BENCHES {
        run(name, "edu-tiny");
    }
}
