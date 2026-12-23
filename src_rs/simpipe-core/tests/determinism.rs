//! Host parallelism must never change simulated results.

use simpipe_core::config::preset;
use simpipe_core::gpu::{self, ExecModel, Gpu, LaunchStats};
use simpipe_core::par::map_indexed;
use simpipe_core::sim::{Program, Simulation};

fn example(rel: &str) -> String {
    let path = format!("{}/../../examples/{rel}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

/// Launch `kernel` on a 16-SM GPU with `threads` host threads; returns the
/// statistics (or error) and the contents of every buffer afterwards.
fn launch(
    model: ExecModel,
    kernel: &str,
    threads: u32,
    buffers: &[(usize, bool)],
    scalars: &[u32],
    grid: [u32; 3],
    block: [u32; 3],
) -> (Result<LaunchStats, String>, Vec<Vec<u32>>) {
    let mut cfg = gpu::preset("research-medium").unwrap();
    cfg.host_threads = threads;
    cfg.exec_model = model;
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(&example(kernel)).unwrap();
    let mut seed = 7u64;
    let mut params = vec![];
    let mut addrs = vec![];
    for &(n, random) in buffers {
        let a = g.alloc(4 * n as u64);
        let vals: Vec<u32> = (0..n).map(|_| if random { lcg(&mut seed) % 1000 } else { 0 }).collect();
        g.write_u32s(a, &vals);
        params.push(a as u32);
        addrs.push((a, n));
    }
    params.extend_from_slice(scalars);
    let st = g.launch(&k, grid, block, &params).map_err(|e| e.to_string());
    let mem = addrs.iter().map(|&(a, n)| g.read_u32s(a, n)).collect();
    (st, mem)
}

fn same_for_all_thread_counts(
    kernel: &str,
    buffers: &[(usize, bool)],
    scalars: &[u32],
    grid: [u32; 3],
    block: [u32; 3],
) {
    same_for_all_thread_counts_in(ExecModel::Simt, kernel, buffers, scalars, grid, block);
}

fn same_for_all_thread_counts_in(
    model: ExecModel,
    kernel: &str,
    buffers: &[(usize, bool)],
    scalars: &[u32],
    grid: [u32; 3],
    block: [u32; 3],
) {
    let reference = launch(model, kernel, 1, buffers, scalars, grid, block);
    for threads in [2, 3, 8] {
        let r = launch(model, kernel, threads, buffers, scalars, grid, block);
        assert!(r == reference, "{kernel} ({model:?}): host_threads={threads} changed the results");
    }
}

#[test]
fn gpu_its_and_mimd_are_independent_of_host_threads() {
    for model in [ExecModel::Its, ExecModel::Mimd] {
        let n = 64u32;
        let nn = (n * n) as usize;
        same_for_all_thread_counts_in(
            model,
            "gpu/matmul_tiled.simt",
            &[(nn, true), (nn, true), (nn, false)],
            &[n],
            [n / 16, n / 16, 1],
            [16, 16, 1],
        );
        same_for_all_thread_counts_in(
            model,
            "gpu/histogram_atomic.simt",
            &[(8192, true), (16, false)],
            &[8192, 16],
            [32, 1, 1],
            [256, 1, 1],
        );
        same_for_all_thread_counts_in(
            model,
            "gpu/reduce_shared.simt",
            &[(8192, true), (32, false)],
            &[8192],
            [32, 1, 1],
            [256, 1, 1],
        );
        same_for_all_thread_counts_in(
            model,
            "gpu/warp_shuffle_reduce.simt",
            &[(8192, true), (1, false)],
            &[8192],
            [32, 1, 1],
            [256, 1, 1],
        );
        // The divergence demo exercises convergence barriers (ITS).
        same_for_all_thread_counts_in(
            model,
            "gpu/divergence_demo.simt",
            &[(4096, false)],
            &[],
            [32, 1, 1],
            [128, 1, 1],
        );
    }
}

#[test]
fn gpu_matmul_is_independent_of_host_threads() {
    let n = 64u32;
    let nn = (n * n) as usize;
    same_for_all_thread_counts(
        "gpu/matmul_tiled.simt",
        &[(nn, true), (nn, true), (nn, false)],
        &[n],
        [n / 16, n / 16, 1],
        [16, 16, 1],
    );
}

#[test]
fn gpu_atomics_across_sms_are_independent_of_host_threads() {
    // Global atomics from every SM hit the same 16 bins.
    same_for_all_thread_counts(
        "gpu/histogram_atomic.simt",
        &[(16384, true), (16, false)],
        &[16384, 16],
        [64, 1, 1],
        [256, 1, 1],
    );
}

#[test]
fn gpu_reduction_is_independent_of_host_threads() {
    same_for_all_thread_counts(
        "gpu/reduce_shared.simt",
        &[(32768, true), (128, false)],
        &[32768],
        [128, 1, 1],
        [256, 1, 1],
    );
}

#[test]
fn gpu_errors_are_independent_of_host_threads() {
    // The grid covers more elements than the buffers hold: some SM faults.
    let r = launch(
        ExecModel::Simt,
        "gpu/vector_add.simt",
        1,
        &[(3000, true), (3000, true), (3000, false)],
        &[16384],
        [64, 1, 1],
        [256, 1, 1],
    );
    assert!(r.0.is_err());
    same_for_all_thread_counts(
        "gpu/vector_add.simt",
        &[(3000, true), (3000, true), (3000, false)],
        &[16384],
        [64, 1, 1],
        [256, 1, 1],
    );
}

fn multicore_sim(model: &str) -> Simulation {
    let mut cfg = preset(model).unwrap();
    cfg.cores = 4;
    let prog = Program::RiscvAsm(example("riscv/pointer_chase.s"));
    Simulation::new(cfg, &prog, &[]).unwrap()
}

#[test]
fn multicore_results_do_not_depend_on_step_size() {
    // Idle cores skip their idle cycles independently; chunking the run into
    // small steps (as the GUI and SMARTS do) must not change anything.
    for model in ["ooo-medium", "inorder-dual"] {
        let mut a = multicore_sim(model);
        let whole = a.run().unwrap();
        let mut b = multicore_sim(model);
        let mut k = 1;
        while b.step(k).unwrap() {
            k = k % 97 + 13;
        }
        let mut chunked = b.stats();
        let mut whole = whole;
        chunked.host_seconds = 0.0;
        chunked.kips = 0.0;
        whole.host_seconds = 0.0;
        whole.kips = 0.0;
        assert_eq!(whole, chunked, "{model}");
    }
}

#[test]
fn parallel_batch_runs_match_sequential_ones() {
    let src = example("riscv/mlp.s");
    let configs = ["ooo-small", "ooo-medium", "inorder-dual", "simpipe-mt"];
    let run = |i: usize| {
        let mut st =
            Simulation::new(preset(configs[i]).unwrap(), &Program::RiscvAsm(src.clone()), &[]).unwrap().run().unwrap();
        st.host_seconds = 0.0;
        st.kips = 0.0;
        st
    };
    let seq = map_indexed(configs.len(), 1, run);
    let par = map_indexed(configs.len(), 4, run);
    assert_eq!(seq, par);
}
