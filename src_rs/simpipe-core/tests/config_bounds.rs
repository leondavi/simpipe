//! Configuration validation: timings and sizes that would hang the
//! simulator or exhaust host memory are rejected with a message, and every
//! shipped configuration (CPU, GPU and DRAM presets, example files) stays
//! valid.

use simpipe_core::config::{preset, SimConfig, PRESETS};
use simpipe_core::mem::DRAM_PRESET_NAMES;

fn with(model: &str, sets: &[(&str, &str)]) -> Result<(), String> {
    let mut cfg = preset(model).unwrap();
    for (k, v) in sets {
        cfg.set(k, v).map_err(|e| e.to_string())?;
    }
    cfg.validate().map_err(|e| e.to_string())
}

fn examples_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

#[test]
fn every_shipped_configuration_validates() {
    for &(name, _) in PRESETS {
        with(name, &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
        for dram in DRAM_PRESET_NAMES {
            with(name, &[("mem.dram.preset", dram)]).unwrap_or_else(|e| panic!("{name} + {dram}: {e}"));
        }
        // A sliced L3 and a mesh, multithreaded on 16 cores.
        if preset(name).unwrap().mem.l3.is_some() {
            with(name, &[("cores", "16"), ("sim.multithreaded", "true"), ("mem.noc.topology", "mesh")])
                .unwrap_or_else(|e| panic!("{name} mesh: {e}"));
        }
    }
    for name in simpipe_core::gpu::PRESETS {
        let g = simpipe_core::gpu::preset(name).unwrap();
        g.validate().unwrap_or_else(|e| panic!("gpu {name}: {e}"));
        for dram in DRAM_PRESET_NAMES {
            let set = vec![format!("dram.preset={dram}")];
            simpipe_core::hetero::gpu_config_with(name, &set).unwrap_or_else(|e| panic!("gpu {name} + {dram}: {e}"));
        }
    }
    let dir = examples_dir().join("configs");
    let mut n = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        let s = p.to_str().unwrap();
        if s.ends_with(".toml") || s.ends_with(".json") {
            let cfg = SimConfig::from_file(s).unwrap_or_else(|e| panic!("{s}: {e}"));
            cfg.validate().unwrap_or_else(|e| panic!("{s}: {e}"));
            n += 1;
        }
    }
    assert!(n >= 3, "example configurations in {}", dir.display());
}

/// A column slot or precharge wait longer than a refresh interval left no
/// room for an access between refreshes, and the DRAM controller looped
/// forever on the first read (tCCD, tRTP) or write (CWL, tWR).
#[test]
fn dram_timings_that_cannot_fit_between_refreshes_are_rejected() {
    for key in ["t_ccd", "t_rtp", "t_wr", "t_cwl"] {
        let k = format!("mem.dram.{key}");
        let e = with("ooo-medium", &[(&k, "30000")]).unwrap_err();
        assert!(
            e.contains("mem.dram.t_refi must be 0 (no refresh) or longer than a refresh plus the longest row"),
            "{e}"
        );
        with("ooo-medium", &[(&k, "20000")]).unwrap_or_else(|e| panic!("{key} = 20000: {e}"));
        with("ooo-medium", &[(&k, "30000"), ("mem.dram.t_refi", "0")]).unwrap();
    }
    // In nCK of a DRAM preset, converted to core cycles.
    let e = with("ooo-medium", &[("mem.dram.preset", "ddr5-4800"), ("mem.dram.t_wr", "12000")]).unwrap_err();
    assert!(e.contains("t_refi"), "{e}");
    // The GPU's DRAM is checked the same way.
    let e = simpipe_core::hetero::gpu_config_with("edu-small", &["dram.t_ccd=1000000".into()]).unwrap_err().to_string();
    assert!(e.contains("dram.t_refi must be 0"), "{e}");
}

/// Sizes and counts allocated up front have upper bounds: a 16 GiB L2
/// allocated 4 GB of host memory before the run started, and 2^31 DRAM
/// channels passed validation.
#[test]
fn sizes_that_drive_allocations_are_bounded() {
    let cases: &[(&[(&str, &str)], &str)] = &[
        (&[("mem.l2.size_kb", "16777216")], "mem.l2.size_kb must be <= 1048576"),
        (&[("mem.l1d.line_bytes", "4"), ("mem.l1d.size_kb", "131072")], "mem.l1d holds 33554432 lines"),
        (&[("mem.l1d.line_bytes", "8192")], "mem.l1d.line_bytes must be <= 4096"),
        (&[("mem.l2.assoc", "131072")], "mem.l2.assoc must be <= 65536"),
        (&[("mem.l3.mshrs", "2000000")], "mem.l3.mshrs must be <= 1048576"),
        (&[("mem.l1d.ports", "2000000")], "mem.l1d.ports must be <= 1048576"),
        (&[("cores", "256"), ("mem.l2.size_kb", "1048576")], "the caches of all 256 cores hold"),
        (&[("mem.dram.channels", "2147483647")], "mem.dram.channels must be <= 64"),
        (&[("mem.dram.banks", "4096")], "mem.dram.banks must be <= 1024"),
        (&[("mem.dram.write_queue", "100000")], "mem.dram.write_queue must be <= 65536"),
        (&[("ooo.int_phys_regs", "100000")], "ooo.int_phys_regs must be <= 65536"),
        (&[("ooo.fp_phys_regs", "100000")], "ooo.fp_phys_regs must be <= 65536"),
        (&[("ooo.vec_phys_regs", "100000")], "ooo.vec_phys_regs must be <= 65536"),
        (&[("ooo.fus.0.count", "5000")], "ooo.fus.0.count"),
        (&[("sim.max_samples", "1048577")], "sim.max_samples must be <= 1048576"),
        (&[("cores", "257")], "cores must be <= 256"),
    ];
    for (sets, want) in cases {
        let e = with("ooo-medium", sets).unwrap_err();
        assert!(e.contains(want), "{sets:?}: {e}");
    }
    // At the limits, the configuration is valid.
    for sets in [
        &[("mem.l2.size_kb", "1048576")][..],
        &[("mem.dram.channels", "64"), ("mem.dram.banks", "1024")],
        &[("ooo.int_phys_regs", "65536"), ("sim.max_samples", "1048576"), ("ooo.fus.0.count", "1024")],
        &[("cores", "64"), ("mem.l2.size_kb", "8192")],
    ] {
        with("ooo-medium", sets).unwrap_or_else(|e| panic!("{sets:?}: {e}"));
    }
    // The GPU: register file, local memory and the caches of every CU.
    let gpu = |set: &[&str]| {
        let set: Vec<String> = set.iter().map(|s| s.to_string()).collect();
        simpipe_core::hetero::gpu_config_with("research-large", &set).map_err(|e| e.to_string())
    };
    for (set, want) in [
        (&["regs_per_sm=16777216"][..], "regs_per_sm must be at most 1048576"),
        (&["shared_mem_per_sm=1073741824"], "shared_mem_per_sm (local memory per CU) must be at most 16777216"),
        (&["num_sms=4096", "l1.size_kb=1048576"], "the L1s of 4096 CUs and the L2 hold"),
        (&["l2.size_kb=2097152"], "l2.size_kb must be <= 1048576"),
        (&["dram.channels=1000"], "dram.channels must be <= 64"),
        (&["l2_slices=2048"], "l2_slices must be in 1..=1024"),
        (&["num_sms=5000"], "at most 4096 CUs"),
    ] {
        let e = gpu(set).unwrap_err();
        assert!(e.contains(want), "{set:?}: {e}");
    }
    gpu(&["regs_per_sm=1048576", "shared_mem_per_sm=16777216"]).unwrap();
}
