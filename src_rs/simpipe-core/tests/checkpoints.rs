//! Checkpoints continue a program exactly: a restored run produces the same
//! output, exit code, registers and instruction count as a run that was
//! never interrupted, under functional and timing models alike. Also the
//! basic-block-vector format and the SimPoint flow.

use std::collections::BTreeMap;

use simpipe_core::bbv::run_bbv;
use simpipe_core::checkpoint::{take_checkpoints, Checkpoint, CkptAt};
use simpipe_core::config::preset;
use simpipe_core::isa::{run_functional, Frontend};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::simpoint::{parse_simpoints, run_plan, save_plan, SimpointPlan};

fn example(rel: &str) -> Program {
    Program::from_file(&format!("{}/../../examples/bin/{rel}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn argv() -> Vec<String> {
    vec!["bench".to_string()]
}

/// Everything observable at the end of a run.
#[derive(Debug, PartialEq)]
struct Outcome {
    insts: u64,
    exit: Option<i64>,
    output: Vec<u8>,
    regs: Vec<(String, u64)>,
}

fn finish(fe: &mut dyn Frontend) -> Outcome {
    run_functional(fe, u64::MAX).unwrap();
    Outcome {
        insts: fe.instret(),
        exit: fe.exit_code(),
        output: fe.output().to_vec(),
        regs: fe.regs().into_iter().map(|r| (r.name, r.value)).collect(),
    }
}

/// Checkpoints of `prog` at `at`, written to bytes and read back.
fn checkpoints(prog: &Program, at: &[CkptAt]) -> Vec<Checkpoint> {
    let (mut fe, syms) = prog.frontend(&argv(), &[], false).unwrap();
    take_checkpoints(fe.as_mut(), &syms, &prog.meta(), &argv(), at)
        .unwrap()
        .into_iter()
        .map(|c| Checkpoint::from_bytes(&c.to_bytes()).unwrap())
        .collect()
}

#[test]
fn restored_functional_runs_match_uninterrupted_ones() {
    // CoreMark exercises the heap, printf (x87 on x86-64), the time calls;
    // the Embench programs and Dhrystone the rest of the C library.
    for rel in ["riscv/coremark", "x86/coremark", "riscv/embench-picojpeg", "x86/dhrystone"] {
        let prog = example(rel);
        let (mut fe, symbols) = prog.frontend(&argv(), &[], false).unwrap();
        let whole = finish(fe.as_mut());
        let at: Vec<CkptAt> = [1, whole.insts / 3, whole.insts / 2, whole.insts - 1].map(CkptAt::Insts).to_vec();
        for (c, a) in checkpoints(&prog, &at).iter().zip(&at) {
            assert_eq!(CkptAt::Insts(c.meta.instret), *a);
            let (mut fe, syms) = c.restore(false).unwrap();
            assert_eq!(syms, symbols, "{rel}");
            assert_eq!(finish(fe.as_mut()), whole, "{rel} restored at {a:?}");
        }
    }
}

#[test]
fn restored_timing_runs_produce_the_same_program_results() {
    // Embench programs print nothing time-dependent: their output and exit
    // code are those of the uninterrupted run whatever the core.
    let prog = example("riscv/embench-crc32");
    let (mut fe, _) = prog.frontend(&argv(), &[], false).unwrap();
    let whole = finish(fe.as_mut());
    let mid = whole.insts / 2;
    let c = &checkpoints(&prog, &[CkptAt::Insts(mid)])[0];
    for p in ["inorder-scalar", "ooo-large"] {
        let mut sim = Simulation::new(preset(p).unwrap(), &Program::Checkpoint(c.clone()), &[]).unwrap();
        let st = sim.run().unwrap();
        assert_eq!(st.exit_code, whole.exit, "{p}");
        assert_eq!(sim.output().as_bytes(), &whole.output[..], "{p}");
        // The timing model commits exactly the rest of the program.
        assert_eq!(st.insts + mid, whole.insts, "{p}");
        let regs: Vec<(String, u64)> = sim.regs(0, 0).into_iter().map(|r| (r.name, r.value)).collect();
        assert_eq!(regs, whole.regs, "{p}");
    }
    // A warm-up after the restore and a detailed window both count from the
    // checkpoint.
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.warmup_insts = 10_000;
    cfg.sim.max_insts = 50_000;
    let st = Simulation::new(cfg, &Program::Checkpoint(c.clone()), &[]).unwrap().run().unwrap();
    assert_eq!(st.insts, 50_000);
}

#[test]
fn a_checkpoint_of_a_restored_program_is_identical() {
    let prog = example("riscv/coremark");
    let c = &checkpoints(&prog, &[CkptAt::Insts(400_000)])[0];
    let (fe, syms) = c.restore(false).unwrap();
    let again = Checkpoint::capture(fe.as_ref(), &syms, prog.meta(), &argv(), CkptAt::Insts(400_000)).unwrap();
    assert_eq!(again.to_bytes(), c.to_bytes());
    assert_eq!(c.meta.isa, "riscv");
    assert_eq!(c.meta.reason, "insts");
    assert_eq!(c.meta.program, prog.meta());
}

#[test]
fn region_of_interest_checkpoints_start_at_the_marker() {
    // 50 untimed iterations, the ROI-begin marker, 300 iterations, ROI end.
    let src = "
        li t0, 50
    1:  addi t0, t0, -1
        bnez t0, 1b
        li a0, 1
        li a7, 0x5150
        ecall
        li t0, 300
    2:  addi t0, t0, -1
        bnez t0, 2b
        li a0, 0
        li a7, 0x5150
        ecall
        li a0, 7
        li a7, 93
        ecall
    ";
    let prog = Program::RiscvAsm(src.into());
    let cs = checkpoints(&prog, &[CkptAt::Roi, CkptAt::Insts(10)]);
    // li, 50 * 2, li a0, li a7 (lui + addi), ecall.
    assert_eq!(cs[0].meta.instret, 1 + 100 + 4);
    assert_eq!(cs[0].meta.reason, "roi");
    assert_eq!(cs[1].meta.instret, 10);
    // Restored with sim.roi_only, exactly the region is timed.
    let mut cfg = preset("inorder-scalar").unwrap();
    cfg.sim.roi_only = true;
    let mut sim = Simulation::new(cfg, &Program::Checkpoint(cs[0].clone()), &[]).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(st.insts, 1 + 600 + 4);
    assert_eq!(st.exit_code, Some(7));
    // A program without a marker cannot be checkpointed at it.
    let plain = Program::RiscvAsm("li a0, 0\nli a7, 93\necall\n".into());
    let (mut fe, syms) = plain.frontend(&[], &[], false).unwrap();
    let e = take_checkpoints(fe.as_mut(), &syms, &plain.meta(), &[], &[CkptAt::Roi]).unwrap_err();
    assert!(e.to_string().contains("without reaching a region-of-interest marker"), "{e}");
    let (mut fe, syms) = plain.frontend(&[], &[], false).unwrap();
    let e = take_checkpoints(fe.as_mut(), &syms, &plain.meta(), &[], &[CkptAt::Insts(99)]).unwrap_err();
    assert!(e.to_string().contains("before instruction 99"), "{e}");
}

#[test]
fn damaged_or_foreign_files_are_rejected() {
    let prog = example("riscv/embench-crc32");
    let good = checkpoints(&prog, &[CkptAt::Insts(1000)])[0].to_bytes();
    let err = |b: &[u8]| Checkpoint::from_bytes(b).unwrap_err().to_string();
    assert!(err(b"\x7fELF....").contains("bad magic"));
    let mut v = good.clone();
    v[8] = 99; // format version
    assert!(err(&v).contains("format version 99 is not supported"));
    let mut v = good.clone();
    let mid = v.len() / 2;
    v[mid] ^= 1;
    assert!(err(&v).contains("SHA-256 mismatch"));
    assert!(err(&good[..good.len() - 100]).contains("SHA-256 mismatch"));
    // A checkpoint file loads as a program.
    let dir = std::env::temp_dir().join(format!("simpipe-ckpt-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("p.ckpt");
    std::fs::write(&path, &good).unwrap();
    assert!(matches!(Program::from_file(&path.to_string_lossy()).unwrap(), Program::Checkpoint(_)));
    std::fs::write(&path, &good[..40]).unwrap();
    assert!(Program::from_file(&path.to_string_lossy()).unwrap_err().to_string().contains("p.ckpt"));
    std::fs::remove_dir_all(&dir).unwrap();
    // A restored program brings its own inputs.
    let c = Checkpoint::from_bytes(&good).unwrap();
    let io = simpipe_core::sim::RunIo { stdin: b"x".to_vec(), ..Default::default() };
    let e = Simulation::new_io(preset("ooo-small").unwrap(), &[Program::Checkpoint(c)], &[], &io).err().unwrap();
    assert!(e.to_string().contains("carries its own"), "{e}");
}

/// Parse one `.bb` line into (id, count) pairs.
fn bb_line(line: &str) -> Vec<(u64, u64)> {
    let rest = line.strip_prefix('T').unwrap_or_else(|| panic!("line does not start with T: {line}"));
    rest.split(' ')
        .map(|pair| {
            let mut it = pair.split(':');
            assert_eq!(it.next(), Some(""), "{pair}");
            let id = it.next().unwrap().parse().unwrap();
            let n = it.next().unwrap().parse().unwrap();
            assert!(it.next().is_none(), "{pair}");
            (id, n)
        })
        .collect()
}

#[test]
fn basic_block_vectors_follow_the_simpoint_format() {
    for rel in ["riscv/coremark", "x86/embench-crc32"] {
        let prog = example(rel);
        let (mut fe, _) = prog.frontend(&argv(), &[], false).unwrap();
        let mut out = Vec::new();
        let interval = 100_000;
        let s = run_bbv(fe.as_mut(), interval, u64::MAX, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len() as u64, s.intervals);
        assert_eq!(s.intervals, s.insts.div_ceil(interval));
        let (mut total, mut max_id) = (0, 0);
        for (i, line) in lines.iter().enumerate() {
            let pairs = bb_line(line);
            let sum: u64 = pairs.iter().map(|p| p.1).sum();
            // Every full interval holds exactly `interval` instructions.
            if i + 1 < lines.len() {
                assert_eq!(sum, interval, "{rel} line {i}");
            }
            // Ids ascend within a line; new ids are the next unused ones.
            assert!(pairs.windows(2).all(|w| w[0].0 < w[1].0), "{rel} line {i}");
            assert!(pairs.iter().all(|p| p.0 >= 1 && p.0 <= max_id + pairs.len() as u64 && p.1 > 0));
            max_id = max_id.max(pairs.last().unwrap().0);
            total += sum;
        }
        assert_eq!(total, s.insts);
        assert_eq!(max_id, s.blocks);
        // Deterministic: the same vectors again.
        let (mut fe, _) = prog.frontend(&argv(), &[], false).unwrap();
        let mut again = Vec::new();
        run_bbv(fe.as_mut(), interval, u64::MAX, &mut again).unwrap();
        assert_eq!(again, text.as_bytes(), "{rel}");
    }
}

#[test]
fn simpoints_run_from_checkpoints_and_combine_their_cpi() {
    let prog = example("riscv/coremark");
    let interval = 200_000;
    let points = parse_simpoints("2 0\n9 1\n15 2\n", "0.5 0\n0.25 1\n0.25 2\n").unwrap();
    let plan = SimpointPlan::new(&points, interval, 50_000).unwrap();
    let dir = std::env::temp_dir().join(format!("simpipe-simpoint-test-{}", std::process::id()));
    let (mut fe, syms) = prog.frontend(&argv(), &[], false).unwrap();
    save_plan(fe.as_mut(), &syms, &prog.meta(), &argv(), &plan, &dir).unwrap();
    assert_eq!(SimpointPlan::read_dir(&dir).unwrap(), plan);
    let cfg = preset("inorder-dual").unwrap();
    let r = run_plan(&dir, &cfg, 1).unwrap();
    assert_eq!(r, run_plan(&dir, &cfg, 3).unwrap(), "host threads changed the result");
    assert_eq!(r.points.len(), 3);
    let mut by_cluster = BTreeMap::new();
    for p in &r.points {
        assert_eq!(p.insts, interval);
        assert!((p.cpi - p.cycles as f64 / p.insts as f64).abs() < 1e-12);
        by_cluster.insert(p.cluster, p.cpi);
    }
    let want = 0.5 * by_cluster[&0] + 0.25 * by_cluster[&1] + 0.25 * by_cluster[&2];
    assert!((r.weighted_cpi - want).abs() < 1e-12, "{} vs {want}", r.weighted_cpi);
    assert!((r.weighted_ipc * r.weighted_cpi - 1.0).abs() < 1e-12);
    // Each point restored at its warm-up start and timed from its interval:
    // the same as warming and timing a checkpoint taken there directly.
    let p = &plan.points[1];
    let c = &checkpoints(&prog, &[CkptAt::Insts(p.start)])[0];
    let direct = simpipe_core::simpoint::run_point(c, p, interval, &cfg).unwrap();
    assert_eq!(direct, r.points[1]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The guest file system is part of the state: files written, open
/// descriptors and their offsets survive a checkpoint, and the files the
/// program leaves behind are the same as without one.
#[test]
fn guest_files_and_descriptors_survive_a_checkpoint() {
    for isa in ["x86_64", "riscv64"] {
        let path = format!("{}/tests/data/files_rw.{isa}", env!("CARGO_MANIFEST_DIR"));
        let prog = Program::from_file(&path).unwrap();
        let args = vec!["files_rw".to_string()];
        let io = simpipe_core::sim::RunIo {
            files: vec![("/in/data.txt".into(), b"original input\n".to_vec())],
            ..Default::default()
        };
        let (mut fe, syms) = prog.frontend_io(&args, &io, false).unwrap();
        let whole = finish(fe.as_mut());
        let written = fe.written_files();
        assert!(!written.is_empty());
        // Positions all through the program, where files are being created,
        // written and renamed.
        let at: Vec<CkptAt> = (1..16).map(|k| CkptAt::Insts(whole.insts * k / 16)).collect();
        let (mut fe, _) = prog.frontend_io(&args, &io, false).unwrap();
        let cs = take_checkpoints(fe.as_mut(), &syms, &prog.meta(), &args, &at).unwrap();
        for (c, a) in cs.iter().zip(&at) {
            let c = Checkpoint::from_bytes(&c.to_bytes()).unwrap();
            let (fe, syms) = c.restore(false).unwrap();
            let again = Checkpoint::capture(fe.as_ref(), &syms, prog.meta(), &args, *a).unwrap();
            assert_eq!(again.to_bytes(), c.to_bytes(), "{isa} at {a:?}: re-saved state differs");
            let (mut fe, _) = c.restore(false).unwrap();
            assert_eq!(finish(fe.as_mut()), whole, "{isa} restored at {a:?}");
            assert_eq!(fe.written_files(), written, "{isa} restored at {a:?}");
        }
    }
}

/// RISC-V vector state (v0..v31, vl, vtype, vstart, vxrm, vxsat) is part of
/// a checkpoint, and so is the VLEN it was taken with: a restore under
/// another `vector.vlen` is refused.
#[test]
fn vector_registers_and_vlen_survive_a_checkpoint() {
    // Accumulates into v8 over 400 iterations; the exit code is its sum.
    let src = "
        li t1, 400
        li a1, 8
        vsetvli t0, a1, e32, m1, ta, ma
        csrwi vxrm, 2
        vmv.v.i v8, 0
        vid.v v1
    1:  vadd.vv v8, v8, v1
        vadd.vi v1, v1, 1
        addi t1, t1, -1
        bnez t1, 1b
        vmv.s.x v2, zero
        vredsum.vs v3, v8, v2
        vmv.x.s a0, v3
        csrr t2, vxrm
        add a0, a0, t2
        li a7, 93
        ecall
    ";
    let prog = Program::RiscvAsm(src.into());
    for vlen in [128u32, 256] {
        let frontend = || {
            let (mut fe, syms) = prog.frontend(&[], &[], false).unwrap();
            simpipe_core::checkpoint::set_machine(fe.as_mut(), vlen, 64).unwrap();
            (fe, syms)
        };
        let (mut fe, syms) = frontend();
        let whole = finish(fe.as_mut());
        let at = [CkptAt::Insts(whole.insts / 2), CkptAt::Insts(whole.insts - 3)];
        let (mut fe, _) = frontend();
        for c in take_checkpoints(fe.as_mut(), &syms, &prog.meta(), &[], &at).unwrap() {
            let c = Checkpoint::from_bytes(&c.to_bytes()).unwrap();
            assert_eq!(c.meta.vlen, vlen);
            let (fe, s) = c.restore(false).unwrap();
            let again = Checkpoint::capture(fe.as_ref(), &s, prog.meta(), &[], CkptAt::Insts(c.meta.instret)).unwrap();
            assert_eq!(again.to_bytes(), c.to_bytes(), "VLEN {vlen}: re-saved state differs");
            let (mut fe, _) = c.restore(false).unwrap();
            assert_eq!(finish(fe.as_mut()), whole, "VLEN {vlen}, restored at {}", c.meta.instret);
            // Under a timing model with the same VLEN: the same exit code.
            let mut cfg = preset("ooo-medium").unwrap();
            cfg.vector.vlen = vlen;
            cfg.vector.datapath_bits = cfg.vector.datapath_bits.min(vlen);
            let st = Simulation::new(cfg.clone(), &Program::Checkpoint(c.clone()), &[]).unwrap().run().unwrap();
            assert_eq!(st.exit_code, whole.exit, "VLEN {vlen} timed");
            // Under another VLEN: refused, naming both.
            cfg.vector.vlen = if vlen == 128 { 256 } else { 128 };
            cfg.vector.datapath_bits = cfg.vector.datapath_bits.min(cfg.vector.vlen);
            let e = Simulation::new(cfg, &Program::Checkpoint(c.clone()), &[]).err().unwrap().to_string();
            assert!(e.contains(&format!("taken with VLEN {vlen} bits")), "{e}");
        }
    }
}

/// A process with an attached GPU (heterogeneous mode) cannot be saved: the
/// device's memory and queues are not part of a checkpoint.
#[test]
fn a_process_with_a_gpu_is_not_checkpointed() {
    let p = simpipe_core::isa::riscv::asm::assemble("li a0, 0\nli a7, 93\necall\n").unwrap();
    let mut mem = simpipe_core::mem::GuestMemory::new();
    let img = p.load(&mut mem);
    let mut fe = simpipe_core::isa::riscv::RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
    let gpu = simpipe_core::gpu::preset("edu-tiny").unwrap();
    fe.env.gpu = Some(simpipe_core::hetero::DeviceHandle::new(&gpu).unwrap());
    let e = Checkpoint::capture(&fe, &BTreeMap::new(), Default::default(), &[], CkptAt::Insts(0)).unwrap_err();
    assert!(e.to_string().contains("attached GPU"), "{e}");
    fe.env.gpu = None;
    assert!(Checkpoint::capture(&fe, &BTreeMap::new(), Default::default(), &[], CkptAt::Insts(0)).is_ok());
}

/// Checkpoints hold architectural state only: a frontend on a wrong path
/// (speculative registers and store overlay) refuses to be saved, and a
/// restored program run with wrong-path execution gives the uninterrupted
/// program's results.
#[test]
fn checkpoints_and_wrong_path_execution() {
    let prog = example("riscv/embench-crc32");
    let (mut fe, syms) = prog.frontend(&argv(), &[], false).unwrap();
    run_functional(fe.as_mut(), 1000).unwrap();
    let pc = fe.pc();
    assert!(fe.spec_enter(pc + 4));
    let e = Checkpoint::capture(fe.as_ref(), &syms, prog.meta(), &argv(), CkptAt::Insts(1000)).unwrap_err();
    assert!(e.to_string().contains("wrong path"), "{e}");
    fe.spec_exit();
    let c = Checkpoint::capture(fe.as_ref(), &syms, prog.meta(), &argv(), CkptAt::Insts(1000)).unwrap();
    let (mut whole, _) = prog.frontend(&argv(), &[], false).unwrap();
    let whole = finish(whole.as_mut());
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.ooo.wrong_path = true;
    let mut sim = Simulation::new(cfg, &Program::Checkpoint(c), &[]).unwrap();
    let st = sim.run().unwrap();
    assert_eq!((st.exit_code, st.insts + 1000), (whole.exit, whole.insts));
    assert_eq!(sim.output().as_bytes(), &whole.output[..]);
}

/// The cache-block size a program sees (cbo.zero, hwprobe) is saved with a
/// checkpoint: a restore under another `mem.l1d.line_bytes` is refused, and
/// the saved size is the one cbo.zero keeps using.
#[test]
fn the_cache_block_size_survives_a_checkpoint() {
    // Fill 256 bytes with ones, cbo.zero the first block, exit with the
    // number of zero double words (8 for 64-byte blocks, 16 for 128).
    let src = "
        la a0, buf
        li t0, -1
        li t1, 32
    1:  sd t0, 0(a0)
        addi a0, a0, 8
        addi t1, t1, -1
        bnez t1, 1b
        la a0, buf
        cbo.zero (a0)
        li a1, 0
        li t1, 32
    2:  ld t2, 0(a0)
        bnez t2, 3f
        addi a1, a1, 1
    3:  addi a0, a0, 8
        addi t1, t1, -1
        bnez t1, 2b
        mv a0, a1
        li a7, 93
        ecall
        .data
        .align 8
    buf: .zero 256
    ";
    let prog = Program::RiscvAsm(src.into());
    for (line, zeros) in [(64u32, 8i64), (128, 16)] {
        let (mut fe, syms) = prog.frontend(&[], &[], false).unwrap();
        simpipe_core::checkpoint::set_machine(fe.as_mut(), 128, line).unwrap();
        let c = take_checkpoints(fe.as_mut(), &syms, &prog.meta(), &[], &[CkptAt::Insts(5)]).unwrap().remove(0);
        assert_eq!(c.meta.line_bytes, line);
        let (mut fe, _) = c.restore(false).unwrap();
        assert_eq!(finish(fe.as_mut()).exit, Some(zeros), "{line}-byte blocks, functional");
        let mut cfg = preset("ooo-small").unwrap();
        cfg.mem.l1d.line_bytes = line;
        let st = Simulation::new(cfg.clone(), &Program::Checkpoint(c.clone()), &[]).unwrap().run().unwrap();
        assert_eq!(st.exit_code, Some(zeros), "{line}-byte blocks, timed");
        cfg.mem.l1d.line_bytes = if line == 64 { 128 } else { 64 };
        let e = Simulation::new(cfg, &Program::Checkpoint(c.clone()), &[]).err().unwrap().to_string();
        assert!(e.contains(&format!("taken with {line}-byte cache blocks")), "{e}");
        // Program arguments cannot be given to a restored program (argv[0],
        // the file name front ends pass, can).
        let args = ["prog".to_string(), "x".to_string()];
        let mut cfg = preset("ooo-small").unwrap();
        cfg.mem.l1d.line_bytes = line;
        let e = Simulation::new(cfg, &Program::Checkpoint(c.clone()), &args).err().unwrap();
        assert!(e.to_string().contains("keeps the arguments"), "{e}");
    }
}
