//! Compiled RISC-V programs using the vector extension and the newer scalar
//! extensions (built by `tests/data/build_rvv.sh` with clang 21).
//!
//! The expected output of each program was produced by QEMU 10.2
//! (`qemu-riscv64 -cpu max`, VLEN 128 and 1024), and the scalar builds of
//! the same sources print the same lines. The binaries are pinned by their
//! SHA-256 so the expectations stay tied to the validated files.

use simpipe_core::config::preset;
use simpipe_core::isa::{run_functional, UarchParams};
use simpipe_core::meta::sha256_hex;
use simpipe_core::sim::{Program, Simulation};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");

const KERNELS_OUT: &str = "rvv kernels
saxpy 5dac837df9f205fb
daxpy 8cf32dc817da3119
copy 9552a46d71e406f1
vcopy 33208fe21178ec3f
strlen 0000000008e62ce4
isum 0000000000112fe4
imax 0000000000018557
fsum 4a0a7a7f9b2add3b
ddot 3fe7c1552d154f1d
fmatmul 974b19e0e0e472d1
imatmul 35470433eeb7fc67
cond 15e08bff5d753bdb
gather fee09072c5dd2152
widen af76a16c13d63c7d
convert be68b87bf87649f3
";

const HALF_OUT: &str = "haxpy 10a04867edfed5c6
hdiv 984cebf1d568771b
widen 121d500ea0d5cf13
narrow 406353e8265f3b1a
hsum 7710c4e849fd606d
";

const BITMANIP_OUT: &str = "bits 05ebb8c3ba969d8c
half 541695fbe97c4c9f
cbo 7f4422ab3acc0980
zcb c6bf0a0fb7a0b6a0
";

/// (file, SHA-256, expected output)
const PROGRAMS: &[(&str, &str, &str)] = &[
    ("rvv_kernels.riscv64", "dc978f00ea19644a5fd53d0fbe5f19800d3beb3f346592d213e3be415855c013", KERNELS_OUT),
    ("rvv_kernels_scalar.riscv64", "e7cdc867e986974abf23303520e0941d82c0170d0dbdf52ae337a7054b55d7b9", KERNELS_OUT),
    ("rvv_half.riscv64", "50c309add78321dd376f8027f92d679f3764dbab926de068e061aba2d1153b27", HALF_OUT),
    ("rvv_half_scalar.riscv64", "1f033d468a9f8e691eb348c7dae005414a744a08c9260c06096bd01997d80d0a", HALF_OUT),
    ("bitmanip.riscv64", "922abae88d4537af82c34cf3f25668ddfad36dcdf276bade458da29809e34bbf", BITMANIP_OUT),
];

fn load(name: &str) -> Program {
    Program::from_file(&format!("{DATA}{name}")).unwrap()
}

/// Run functionally at VLEN `vlen`; returns (output, instructions).
fn run_at(name: &str, vlen: u32) -> (String, u64) {
    let (mut fe, _) = load(name).frontend(&[name.to_string()], &[], false).unwrap();
    fe.set_memory_protection(true, 64);
    fe.set_uarch(&UarchParams { vlen, vec_datapath_bits: 128, line_bytes: 64 });
    let n = run_functional(fe.as_mut(), 50_000_000).unwrap_or_else(|e| panic!("{name} (VLEN {vlen}): {e}"));
    assert_eq!(fe.exit_code(), Some(0), "{name}");
    (String::from_utf8_lossy(fe.output()).into_owned(), n)
}

#[test]
fn binaries_are_the_validated_ones() {
    for (name, sha, _) in PROGRAMS {
        let data = std::fs::read(format!("{DATA}{name}")).unwrap();
        assert_eq!(sha256_hex(&data), *sha, "{name} changed: re-validate it against QEMU and update the expectations");
    }
}

#[test]
fn programs_print_the_reference_output_at_every_vlen() {
    for (name, _, want) in PROGRAMS {
        let mut insts = vec![];
        for vlen in [128, 256, 512, 1024] {
            let (out, n) = run_at(name, vlen);
            assert_eq!(out, *want, "{name} at VLEN {vlen}");
            insts.push(n);
        }
        // Scalar code does not depend on VLEN; vectorized code does (fewer
        // strip-mined iterations, but loops shorter than one vector take
        // the compiler's scalar fallback, so the count is not monotonic).
        if name.contains("scalar") || name.starts_with("bitmanip") {
            assert!(insts.windows(2).all(|w| w[0] == w[1]), "{name}: {insts:?}");
        } else {
            assert!(insts.windows(2).all(|w| w[1] != w[0]), "{name}: {insts:?}");
        }
    }
}

#[test]
fn vector_code_runs_on_the_timing_models() {
    let (vec_insts, scalar_insts) = (run_at("rvv_kernels.riscv64", 128).1, run_at("rvv_kernels_scalar.riscv64", 128).1);
    assert!(vec_insts < scalar_insts, "vector {vec_insts} vs scalar {scalar_insts} instructions");
    for p in ["ooo-medium", "inorder-dual"] {
        let mut cycles = vec![];
        for name in ["rvv_kernels.riscv64", "rvv_kernels_scalar.riscv64"] {
            let cfg = preset(p).unwrap();
            let run = || Simulation::new(cfg.clone(), &load(name), &[name.to_string()]).unwrap().run().unwrap();
            let st = run();
            assert_eq!(st.exit_code, Some(0), "{p} {name}: {}", st.stop_reason);
            // Deterministic: a second run gives the same cycles.
            assert_eq!(run().cycles, st.cycles, "{p} {name}");
            let c = &st.cores[0];
            if !name.contains("scalar") {
                for class in ["vec_alu", "vec_fp", "vec_perm"] {
                    assert!(c.op_mix.get(class).copied().unwrap_or(0) > 0, "{p}: no {class} micro-ops");
                }
                assert!(c.fu_busy.iter().any(|(n, b)| n == "vec" && *b > 0), "{p}: vector unit idle");
            }
            cycles.push(st.cycles);
        }
        // The vector build is faster on both cores.
        assert!(cycles[0] < cycles[1], "{p}: vector {} vs scalar {} cycles", cycles[0], cycles[1]);
    }
}

#[test]
fn vlen_and_datapath_come_from_the_configuration() {
    let name = "rvv_kernels.riscv64";
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.max_insts = 0;
    let mut results = vec![];
    for (vlen, dp) in [(128, 128), (256, 128), (256, 256)] {
        cfg.vector.vlen = vlen;
        cfg.vector.datapath_bits = dp;
        let st = Simulation::new(cfg.clone(), &load(name), &[name.to_string()]).unwrap().run().unwrap();
        assert_eq!(st.exit_code, Some(0));
        results.push((st.insts, st.cycles));
    }
    // VLEN changes the instruction stream; a wider datapath at the same
    // VLEN executes the same instructions in fewer cycles.
    assert_ne!(results[1].0, results[0].0);
    assert_eq!(results[1].0, results[2].0);
    assert!(results[2].1 < results[1].1, "{results:?}");
    // Bad settings are rejected with a clear message.
    cfg.vector.vlen = 96;
    let e = Simulation::new(cfg.clone(), &load(name), &[]).err().unwrap().to_string();
    assert!(e.contains("vector.vlen"), "{e}");
    cfg.vector.vlen = 128;
    cfg.vector.datapath_bits = 256;
    let e = Simulation::new(cfg, &load(name), &[]).err().unwrap().to_string();
    assert!(e.contains("vector.datapath_bits"), "{e}");
}
