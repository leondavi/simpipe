//! Timing of the RISC-V vector unit against its closed form.
//!
//! A vector instruction over `vl` elements of `sew` bits in a group of
//! LMUL registers takes `LMUL * VLEN / datapath_bits` beats when vl = VLMAX
//! (each register: `VLEN / datapath_bits` beats). With one pipelined vector
//! unit, independent instructions issue one beat per cycle, so a loop of
//! `n` such instructions takes `n * beats` cycles per iteration (plus one
//! cycle for the loop branch on the in-order core, which issues in order
//! behind the vector instructions); a chain of dependent single-beat
//! instructions takes the unit's latency each.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;
use simpipe_core::types::OpClass;

const ITERS: u32 = 400;

fn looped(body: &str, setup: &str) -> String {
    looped_n(body, setup, ITERS)
}

fn looped_n(body: &str, setup: &str, iters: u32) -> String {
    format!(
        ".text\n_start:\n{setup}\n  li t6, {iters}\nloop:\n{body}\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    )
}

fn run(cfg: SimConfig, src: &str) -> SimStats {
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.to_string()), &[]).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
    st
}

fn cfg(model: &str, vlen: u32, dp: u32) -> SimConfig {
    let mut c = preset(model).unwrap();
    c.mem.perfect = true;
    c.vector.vlen = vlen;
    c.vector.datapath_bits = dp;
    c
}

fn latency(c: &SimConfig, class: OpClass) -> u64 {
    let fus = match c.model {
        simpipe_core::config::CoreModel::Ooo => &c.ooo.fus,
        _ => &c.inorder.fus,
    };
    fus.iter().flat_map(|p| p.ops.iter()).find(|o| o.class == class).unwrap().latency as u64
}

/// `n` independent vector adds per iteration (destinations rotate over
/// the aligned groups), cycles per iteration.
fn throughput(c: SimConfig, sew: u32, lmul: u32, n: usize) -> f64 {
    let groups = (8 / lmul).max(1) as usize;
    let body: String = (0..n)
        .map(|k| {
            let d = 8 + lmul as usize * (k % groups) % 24;
            format!("  vadd.vv v{d}, v0, v0\n")
        })
        .collect();
    let setup = format!("  vsetvli t0, zero, e{sew}, m{lmul}, ta, ma");
    // Steady state: the slope between two iteration counts (no warm-up).
    let a = run(c.clone(), &looped_n(&body, &setup, ITERS)).cycles;
    let b = run(c, &looped_n(&body, &setup, 2 * ITERS)).cycles;
    (b - a) as f64 / ITERS as f64
}

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol * want
}

#[test]
fn independent_instructions_take_one_beat_per_cycle() {
    for model in ["ooo-medium", "inorder-dual"] {
        for (vlen, dp) in [(128, 128), (256, 128), (512, 128), (256, 64), (512, 256)] {
            for (sew, lmul) in [(32, 1), (8, 2), (64, 4), (16, 8)] {
                let beats = (lmul * vlen / dp) as f64;
                let n = 16;
                let got = throughput(cfg(model, vlen, dp), sew, lmul, n);
                let branch = if model.starts_with("inorder") { 1.0 } else { 0.0 };
                let want = n as f64 * beats + branch;
                assert!(
                    close(got, want, 0.03),
                    "{model} VLEN {vlen} dp {dp} e{sew} m{lmul}: {got} cycles/iter, want {want}"
                );
            }
        }
    }
}

#[test]
fn short_vectors_take_fewer_beats() {
    // vl = 3 of e32 at VLEN 512 (LMUL 1): 96 bits, one 128-bit beat.
    let body = "  vadd.vv v8, v0, v0\n  vadd.vv v9, v0, v0\n  vadd.vv v10, v0, v0\n  vadd.vv v11, v0, v0\n".repeat(4);
    let st = run(cfg("ooo-medium", 512, 128), &looped(&body, "  li a0, 3\n  vsetvli t0, a0, e32, m1, ta, ma"));
    let got = st.cycles as f64 / ITERS as f64;
    assert!(close(got, 16.0, 0.05), "{got}");
    // Fractional LMUL (mf4 at VLEN 512: 128 bits) is one beat too.
    let st = run(cfg("ooo-medium", 512, 128), &looped(&body, "  vsetvli t0, zero, e8, mf4, ta, ma"));
    let got = st.cycles as f64 / ITERS as f64;
    assert!(close(got, 16.0, 0.05), "{got}");
}

#[test]
fn dependent_chain_pays_the_unit_latency() {
    for model in ["ooo-medium", "inorder-dual"] {
        let c = cfg(model, 128, 128);
        let lat = latency(&c, OpClass::VecAlu) as f64;
        let body = "  vadd.vv v8, v8, v1\n".repeat(16);
        let st = run(c.clone(), &looped(&body, "  vsetvli t0, zero, e32, m1, ta, ma"));
        let got = st.cycles as f64 / ITERS as f64;
        assert!(close(got, 16.0 * lat, 0.05), "{model}: {got} cycles/iter, want {}", 16.0 * lat);
        // FP multiply-add chains wait for vec_fp.
        let fl = latency(&c, OpClass::VecFp) as f64;
        let body = "  vfmacc.vv v8, v1, v2\n".repeat(16);
        let st = run(c, &looped(&body, "  vsetvli t0, zero, e32, m1, ta, ma"));
        let got = st.cycles as f64 / ITERS as f64;
        assert!(close(got, 16.0 * fl, 0.05), "{model}: {got} cycles/iter, want {}", 16.0 * fl);
    }
}

#[test]
fn ordered_fp_reduction_is_a_serial_chain() {
    // vfredosum over vl = 4 elements: four dependent vec_fp steps.
    let c = cfg("ooo-medium", 128, 128);
    let fl = latency(&c, OpClass::VecFp) as f64;
    let body = "  vfredosum.vs v8, v2, v8\n".repeat(8);
    let st = run(c.clone(), &looped(&body, "  vsetvli t0, zero, e32, m1, ta, ma\n  vmv.v.i v8, 0"));
    let got = st.cycles as f64 / ITERS as f64;
    assert!(close(got, 8.0 * 4.0 * fl, 0.05), "{got} cycles/iter, want {}", 32.0 * fl);
    // The unordered sum is a single pass over the data (one beat) plus latency.
    let body = "  vfredusum.vs v8, v2, v8\n".repeat(8);
    let st = run(c, &looped(&body, "  vsetvli t0, zero, e32, m1, ta, ma\n  vmv.v.i v8, 0"));
    let got = st.cycles as f64 / ITERS as f64;
    assert!(close(got, 8.0 * fl, 0.05), "{got} cycles/iter, want {}", 8.0 * fl);
}

#[test]
fn unit_stride_loads_move_two_registers_per_access() {
    // vle32 m8 at VLEN 128 reads 128 bytes: two 64-byte lines, each two
    // accesses of two registers (32 bytes); with two load units that is two
    // cycles per instruction.
    let c = cfg("ooo-medium", 128, 128);
    let loads = c.ooo.fus.iter().find(|p| p.name == "load").unwrap().count as f64;
    let body = "  vle32.v v8, (s0)\n  vle32.v v16, (s0)\n  vle32.v v24, (s0)\n  vle32.v v0, (s0)\n".repeat(2);
    let st = run(
        c.clone(),
        &looped(&body, "  la s0, buf\n  vsetvli t0, zero, e32, m8, ta, ma")
            .replace("ecall\n", "ecall\n.data\n.align 6\nbuf: .zero 256\n"),
    );
    let got = st.cycles as f64 / ITERS as f64;
    let want = 8.0 * 4.0 / loads;
    assert!(close(got, want, 0.05), "{got} cycles/iter, want {want}");
    let c0 = &st.cores[0];
    assert_eq!(c0.loads, 8 * 4 * ITERS as u64);
    // At VLEN 512 a register is a whole line: one access per register.
    let st = run(
        cfg("ooo-medium", 512, 128),
        &looped("  vle32.v v8, (s0)\n".repeat(4).as_str(), "  la s0, buf\n  vsetvli t0, zero, e32, m1, ta, ma")
            .replace("ecall\n", "ecall\n.data\n.align 6\nbuf: .zero 256\n"),
    );
    assert_eq!(st.cores[0].loads, 4 * ITERS as u64);
}

#[test]
fn the_smallest_vector_register_file_still_makes_progress() {
    // A vector load micro-op writes two registers: with 32 architectural
    // registers, 34 is the smallest legal file, and an LMUL 8 load/add loop
    // runs to completion on it (33 used to deadlock and is rejected).
    let mut c = cfg("ooo-medium", 128, 128);
    c.ooo.vec_phys_regs = 33;
    let e = c.validate().unwrap_err().to_string();
    assert!(e.contains("ooo.vec_phys_regs must be >= 34"), "{e}");
    c.ooo.vec_phys_regs = 34;
    let body = "  vle32.v v8, (s0)\n  vadd.vv v16, v8, v8\n  vse32.v v16, (s0)\n";
    let src = looped(body, "  la s0, buf\n  vsetvli t0, zero, e32, m8, ta, ma")
        .replace("ecall\n", "ecall\n.data\n.align 6\nbuf: .zero 256\n");
    let st = run(c, &src);
    assert!(st.insts > 5 * ITERS as u64);
}

#[test]
fn segment_loads_take_one_access_per_line_and_field_pair() {
    // vlseg8e8 with vl = 16 reads 128 bytes whose fields interleave eight
    // registers: four register pairs per 64-byte line, 8 accesses; vle8
    // with LMUL 8 reads the same bytes in 4 (two registers per access).
    let c = cfg("ooo-medium", 128, 128);
    let loads = c.ooo.fus.iter().find(|p| p.name == "load").unwrap().count as f64;
    let data = "ecall\n.data\n.align 6\nbuf: .zero 256\n";
    let seg = run(
        c.clone(),
        &looped(&"  vlseg8e8.v v8, (s0)\n".repeat(4), "  la s0, buf\n  li a0, 16\n  vsetvli t0, a0, e8, m1, ta, ma")
            .replace("ecall\n", data),
    );
    let unit = run(
        c,
        &looped(&"  vle8.v v8, (s0)\n".repeat(4), "  la s0, buf\n  vsetvli t0, zero, e8, m8, ta, ma")
            .replace("ecall\n", data),
    );
    assert_eq!(seg.cores[0].loads, 4 * 8 * ITERS as u64);
    assert_eq!(unit.cores[0].loads, 4 * 4 * ITERS as u64);
    let per_iter = seg.cycles as f64 / ITERS as f64;
    assert!(close(per_iter, 32.0 / loads, 0.06), "{per_iter} cycles/iter, want {}", 32.0 / loads);
}

#[test]
fn vector_registers_limit_the_out_of_order_window() {
    // Long-latency divides with LMUL 8 destinations: few physical vector
    // registers stall rename.
    let body = "  vdiv.vv v8, v16, v24\n  vdiv.vv v16, v24, v8\n".repeat(4);
    let mut c = cfg("ooo-medium", 128, 128);
    let src = looped(&body, "  vsetvli t0, zero, e32, m8, ta, ma");
    c.ooo.vec_phys_regs = 256;
    let wide = run(c.clone(), &src);
    c.ooo.vec_phys_regs = 40;
    let narrow = run(c, &src);
    assert!(narrow.cores[0].stalls.vec_regs_full > wide.cores[0].stalls.vec_regs_full);
    assert!(narrow.cycles >= wide.cycles);
}
