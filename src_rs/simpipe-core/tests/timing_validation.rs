//! Timing-model validation against analytically known results.
//!
//! Each microbenchmark is a RISC-V loop whose steady-state throughput can be
//! derived by hand from the configuration (latencies, widths, policies).
//! These tests pin the models to those first-principles numbers.

use simpipe_core::bpred::{DirKind, UpdateAt};
use simpipe_core::config::{preset, CoreModel, FuOp, MemDepPolicy, SimConfig, ThreadPolicy};
use simpipe_core::isa::riscv::asm::assemble;
use simpipe_core::isa::riscv::RiscvFrontend;
use simpipe_core::isa::{run_functional, Frontend};
use simpipe_core::mem::GuestMemory;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;
use simpipe_core::types::OpClass;

/// A loop running `body` `iters` times (t6 is the loop counter).
fn looped(body: &str, iters: u32, setup: &str) -> String {
    format!(
        ".text\n_start:\n{setup}\n  li t6, {iters}\nloop:\n{body}\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    )
}

fn run(cfg: SimConfig, src: &str) -> SimStats {
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.to_string()), &[]).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(st.exit_code, Some(0), "program must exit cleanly: {}", st.stop_reason);
    st
}

fn perfect(name: &str) -> SimConfig {
    let mut c = preset(name).unwrap();
    c.mem.perfect = true;
    c
}

fn repeat(line: &str, n: usize) -> String {
    (0..n).map(|_| format!("  {line}\n")).collect()
}

const N: u32 = 2000;

#[test]
fn ooo_dependent_add_chain_is_one_per_cycle() {
    let src = looped(&repeat("addi a0, a0, 1", 16), N, "");
    let st = run(perfect("ooo-medium"), &src);
    // 18 instructions per iteration, the 16-long chain takes 16 cycles.
    let expect = 18.0 / 16.0;
    assert!((st.ipc - expect).abs() / expect < 0.05, "ipc {} expected ~{expect}", st.ipc);
}

/// Fetch cycles per loop iteration for `n` 4-byte instructions starting at
/// `start`, with `block`-byte fetch blocks and `width` instructions per cycle
/// (one fetch block per cycle; the taken back-edge ends a cycle).
fn fetch_cycles(start: u64, n: u64, block: u64, width: u64) -> u64 {
    let mut cycles = 0;
    let mut pc = start;
    let end = start + 4 * n;
    while pc < end {
        let blk_end = (pc / block + 1) * block;
        let in_blk = ((blk_end.min(end) - pc) / 4).max(1);
        cycles += in_blk.div_ceil(width);
        pc += 4 * in_blk;
    }
    cycles
}

#[test]
fn ooo_independent_ops_reach_machine_width() {
    let regs = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"];
    let body: String = regs.iter().map(|r| format!("  addi {r}, {r}, 1\n")).collect();
    let src = looped(&body, N, "");
    // `li t6, N` is one instruction, so the loop starts at TEXT_BASE + 4.
    let start = simpipe_core::isa::riscv::asm::TEXT_BASE + 4;
    for name in ["ooo-small", "ooo-medium", "ooo-large"] {
        let cfg = perfect(name);
        let o = &cfg.ooo;
        let fetch = fetch_cycles(start, 18, o.fetch_block_bytes as u64, o.fetch_width as u64) as f64;
        let alus = o.fus.iter().find(|p| p.name == "alu").unwrap().count as f64;
        let cycles = fetch.max(18.0 / o.rename_width as f64).max(18.0 / alus).max(18.0 / o.commit_width as f64);
        let expect = 18.0 / cycles;
        let st = run(cfg, &src);
        assert!((st.ipc - expect).abs() / expect < 0.02, "{name}: ipc {} expected {expect}", st.ipc);
    }
}

#[test]
fn ooo_mul_and_div_latency() {
    let cfg = perfect("ooo-medium");
    let src = looped(&repeat("mul a0, a0, a1", 16), N, "  li a0, 3\n  li a1, 1");
    let st = run(cfg.clone(), &src);
    let expect = 18.0 / (16.0 * 3.0);
    assert!((st.ipc - expect).abs() / expect < 0.06, "mul ipc {} expected ~{expect}", st.ipc);
    let src = looped(&repeat("div a0, a0, a1", 8), N / 4, "  li a0, 1000000\n  li a1, 1");
    let st = run(cfg, &src);
    let expect = 10.0 / (8.0 * 18.0);
    assert!((st.ipc - expect).abs() / expect < 0.08, "div ipc {} expected ~{expect}", st.ipc);
}

#[test]
fn ooo_load_to_use_latency() {
    // Self-referencing pointer: ld a0, 0(a0) forms a chain of L1 hits.
    let setup = "  la a0, cell\n  sd a0, 0(a0)";
    let mut src = looped(&repeat("ld a0, 0(a0)", 16), N, setup);
    src.push_str(".data\ncell: .dword 0\n");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
    let st = run(cfg.clone(), &src);
    // AGU (1) + L1 hit latency cycles per load; every load of the chain
    // hits, so the measured average is that latency exactly.
    let lat = 1.0 + cfg.mem.l1d.hit_latency as f64;
    let expect = 18.0 / (16.0 * lat);
    assert!((st.ipc - expect).abs() / expect < 0.06, "ipc {} expected ~{expect}", st.ipc);
    assert!((st.cores[0].avg_load_latency - lat).abs() < 1e-9, "avg load latency {}", st.cores[0].avg_load_latency);
}

#[test]
fn inorder_width_and_forwarding() {
    let regs = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"];
    let body: String = regs.iter().map(|r| format!("  addi {r}, {r}, 1\n")).collect();
    let indep = looped(&body, N, "");
    let st = run(perfect("inorder-scalar"), &indep);
    assert!(st.ipc > 0.85 && st.ipc <= 1.0, "scalar ipc {}", st.ipc);
    let st = run(perfect("inorder-dual"), &indep);
    assert!(st.ipc > 1.5 && st.ipc <= 2.0, "dual ipc {}", st.ipc);

    let chain = looped(&repeat("addi a0, a0, 1", 16), N, "");
    let st = run(perfect("inorder-scalar"), &chain);
    assert!(st.ipc > 0.85, "forwarding chain ipc {}", st.ipc);
    let mut nofwd = perfect("inorder-scalar");
    nofwd.inorder.forwarding = false;
    let st = run(nofwd.clone(), &chain);
    // Without bypass each dependent op waits for writeback (execute_stages).
    let expect = 18.0 / (16.0 * nofwd.inorder.execute_stages as f64 + 2.0);
    assert!((st.ipc - expect).abs() / expect < 0.15, "no-forwarding ipc {} expected ~{expect}", st.ipc);
}

#[test]
fn multithreading_hides_dependency_latency() {
    // Without forwarding a single thread stalls on every dependence; four
    // threads interleaved by a fine-grained barrel fill those bubbles.
    let chain = looped(&repeat("addi a0, a0, 1", 16), 500, "");
    let mut one = perfect("simpipe-mt");
    one.inorder.threads = 1;
    let mut four = perfect("simpipe-mt");
    four.inorder.threads = 4;
    four.inorder.thread_policy = simpipe_core::config::ThreadPolicy::Rr;
    let s1 = run(one, &chain);
    let s4 = run(four, &chain);
    assert!(s4.ipc > 2.5 * s1.ipc, "MT ipc {} vs single {}", s4.ipc, s1.ipc);
    assert_eq!(s4.insts, 4 * s1.insts);
}

#[test]
fn branch_prediction_matters() {
    // Data-dependent branch on a pseudo-random bit (xorshift).
    let body = "  slli t0, a0, 13\n  xor a0, a0, t0\n  srli t0, a0, 7\n  xor a0, a0, t0\n  slli t0, a0, 17\n  xor a0, a0, t0\n  andi t1, a0, 1\n  beqz t1, 1f\n  addi a1, a1, 1\n1:\n";
    let src = looped(body, N, "  li a0, 88172645463325252");
    let st = run(perfect("ooo-medium"), &src);
    let mut oracle = perfect("ooo-medium");
    oracle.bpred.kind = simpipe_core::bpred::DirKind::Perfect;
    let so = run(oracle, &src);
    let mp = st.cores[0].bpred.cond_mispredicts as f64 / N as f64;
    assert!(mp > 0.35 && mp < 0.65, "random branch mispredict rate {mp}");
    assert_eq!(so.cores[0].bpred.mispredicts, 0);
    assert!(so.ipc > st.ipc * 1.3, "perfect prediction ipc {} vs real {}", so.ipc, st.ipc);
    assert!(st.cores[0].topdown.bad_speculation > 0);
}

#[test]
fn store_to_load_forwarding() {
    let body = "  addi a1, a1, 1\n  sd a1, 0(sp)\n  ld a2, 0(sp)\n  add a3, a3, a2\n";
    let src = looped(body, N, "  addi sp, sp, -16");
    let st = run(preset("ooo-medium").unwrap(), &src);
    assert!(st.cores[0].store_forwards >= N as u64 - 2, "forwards {}", st.cores[0].store_forwards);
}

#[test]
fn memory_order_violations_and_store_sets() {
    // The store address depends on a slow divide; the load to the same
    // address is ready immediately and speculates past the store.
    let body = "  div t2, t3, t4\n  add t5, sp, t2\n  sd a1, 0(t5)\n  ld a2, 0(sp)\n  add a3, a3, a2\n";
    let src = looped(body, 500, "  addi sp, sp, -16\n  li t3, 0\n  li t4, 1");
    let mut ss = preset("ooo-medium").unwrap();
    ss.ooo.mem_dep = MemDepPolicy::StoreSets;
    let st = run(ss, &src);
    let v = st.cores[0].stalls.memory_order_violations;
    assert!(v >= 1, "expected at least one violation");
    assert!(v <= 4, "store sets should learn quickly, got {v} violations");
    let mut cons = preset("ooo-medium").unwrap();
    cons.ooo.mem_dep = MemDepPolicy::Conservative;
    let sc = run(cons, &src);
    assert_eq!(sc.cores[0].stalls.memory_order_violations, 0);
    assert_eq!(sc.insts, st.insts);
}

/// Two loads that conflict with the same store: `ld a2` always reads A,
/// written by the late-address store `sd t6`; `ld a3` alternates between A
/// and B, written by the early store `sd a1`. Training must merge the sets
/// (both take the smaller id) and converge, so the violations stay a small
/// constant instead of one per iteration, and the run is about as fast as
/// with the conservative policy.
#[test]
fn store_sets_converge_when_two_loads_share_a_store() {
    let body = "  andi t4, t6, 1\n  sub t4, zero, t4\n  xor t5, s0, s1\n  and t5, t5, t4\n  xor t5, t5, s1\n\
                \x20 mul t0, s3, a1\n  mul t0, t0, a1\n  mul t0, t0, a1\n  mul t0, t0, a1\n  add t1, s0, t0\n\
                \x20 mul t2, s3, a1\n  add t3, s1, t2\n  sd t6, 0(t1)\n  sd a1, 0(t3)\n  ld a2, 0(s0)\n  ld a3, 0(t5)\n";
    let setup = "  addi sp, sp, -256\n  mv s0, sp\n  addi s1, sp, 128\n  li a1, 1\n  li s3, 0";
    for name in ["ooo-small", "ooo-medium", "ooo-large"] {
        let mut ss = perfect(name);
        ss.ooo.mem_dep = MemDepPolicy::StoreSets;
        let mut cons = ss.clone();
        cons.ooo.mem_dep = MemDepPolicy::Conservative;
        let (a, b) = (run(ss.clone(), &looped(body, 1000, setup)), run(ss, &looped(body, 2000, setup)));
        let (va, vb) = (a.cores[0].stalls.memory_order_violations, b.cores[0].stalls.memory_order_violations);
        assert!(vb <= 8 && vb <= va + 1, "{name}: {va} violations at 1000 iterations, {vb} at 2000");
        let c = run(cons, &looped(body, 2000, setup));
        let ratio = b.cycles as f64 / c.cycles as f64;
        assert!(ratio < 1.05, "{name}: store sets take {} cycles, conservative {}", b.cycles, c.cycles);
    }
}

#[test]
fn dram_latency_and_mlp() {
    // Independent loads to distinct lines of a 32 MiB region: performance is
    // bound by memory-level parallelism (MSHRs).
    let body = "  ld a1, 0(a0)\n  add a2, a2, a1\n  addi a0, a0, 64\n";
    let src = looped(body, 4000, "  li a0, 0x40000000");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
    cfg.mem.l2.as_mut().unwrap().prefetcher = simpipe_core::mem::Prefetcher::None;
    let many = run(cfg.clone(), &src);
    cfg.mem.l1d.mshrs = 1;
    let one = run(cfg, &src);
    assert!(one.cores[0].avg_load_latency > 80.0, "DRAM latency {}", one.cores[0].avg_load_latency);
    assert!(many.ipc > 3.0 * one.ipc, "MLP: ipc {} with 16 MSHRs vs {} with 1", many.ipc, one.ipc);
}

#[test]
fn timing_never_changes_architectural_results() {
    // A mixed program; every model must commit exactly the functional
    // instruction count and produce identical output.
    let src = r#"
.text
_start:
    li s0, 0
    li s1, 300
    la s2, buf
outer:
    andi t0, s0, 63
    slli t0, t0, 3
    add t1, s2, t0
    ld t2, 0(t1)
    mul t3, s0, s0
    add t2, t2, t3
    sd t2, 0(t1)
    andi t4, t3, 4
    beqz t4, skip
    div t5, t3, s1
    add s3, s3, t5
skip:
    addi s0, s0, 1
    blt s0, s1, outer
    la a1, msg
    li a0, 1
    li a2, 5
    li a7, 64
    ecall
    andi a0, s3, 127
    li a7, 93
    ecall
.data
msg: .string "done\n"
buf: .zero 512
"#;
    let prog = assemble(src).unwrap();
    let mut mem = GuestMemory::new();
    let img = prog.load(&mut mem);
    let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
    let n = run_functional(&mut fe, 10_000_000).unwrap();
    let code = fe.exit_code().unwrap();
    for (name, _) in simpipe_core::config::PRESETS {
        let cfg = preset(name).unwrap();
        let threads = if cfg.model == CoreModel::InOrder { cfg.inorder.threads as u64 } else { 1 };
        let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap();
        let st = sim.run().unwrap();
        assert_eq!(st.insts, n * threads, "preset {name}: committed instruction count");
        assert_eq!(st.exit_code, Some(code), "preset {name}: exit code");
        assert_eq!(sim.output(), "done\n", "preset {name}: output");
        assert!(st.ipc > 0.0);
    }
}

#[test]
fn warmup_and_limits() {
    let src = looped(&repeat("addi a0, a0, 1", 4), 100_000, "");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.warmup_insts = 1000;
    cfg.sim.max_insts = 50_000;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src), &[]).unwrap();
    let st = sim.run().unwrap();
    assert!(st.insts >= 50_000 && st.insts < 50_100, "insts {}", st.insts);
    assert_eq!(st.stop_reason, "max_insts reached");
}

#[test]
fn pipeview_and_kanata() {
    let src = looped(&repeat("addi a0, a0, 1", 4), 50, "");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.pipeview_capacity = 100;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src), &[]).unwrap();
    sim.run().unwrap();
    let recs = sim.pipeview(0);
    assert_eq!(recs.len(), 100);
    for r in &recs {
        let s = r.stages;
        assert!(s[0] <= s[2] && s[2] <= s[3] && s[3] < s[4] && s[4] <= s[5], "stage order {:?}", s);
        assert!(!r.disasm.is_empty());
    }
    let k = sim.kanata(0);
    assert!(k.starts_with("Kanata\t0004"));
}

#[test]
fn legacy_gem5_trace_runs() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/legacy/traces/histtab_tid_0_ctr_0.csv");
    let cfg = preset("simpipe-mt").unwrap();
    let mut sim = Simulation::from_trace_path(cfg, path, 0).unwrap();
    let st = sim.run().unwrap();
    let rows = std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).count() as u64 - 1;
    assert_eq!(st.insts, rows * 4);
    assert!(st.ipc > 0.0 && st.ipc <= 1.0);
}

/// A trace directory holds one trace per thread id: each hardware thread
/// replays its own, in ascending tid (numeric, not by name or by part), and
/// the `ctr_<n>` parts of one thread are joined in order.
#[test]
fn legacy_trace_directory_gives_each_thread_its_own_trace() {
    // Straight-line `addi` rows (pc, m_inst), in program order.
    let rows: Vec<String> = (0..1000u64).map(|i| format!("{},{}", 0x1000 + 4 * i, 0x0010_0293)).collect();
    let header = "pc,m_inst";
    let dir = std::env::temp_dir().join(format!("simpipe-trace-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, n: usize| {
        std::fs::write(dir.join(name), format!("{header}\n{}\n", rows[..n].join("\n"))).unwrap();
    };
    // tid 10 sorts after tid 2; tid 2's two parts are joined; the trailing
    // `ctr` numbers must not decide the thread order.
    write("histtab_tid_10_ctr_0.csv", 40);
    write("histtab_tid_2_ctr_1.csv", 7);
    write("histtab_tid_2_ctr_0.csv", 10);
    write("histtab_tid_1_ctr_5.csv", 300);
    write("histtab_tid_0_ctr_9.csv", rows.len());
    std::fs::write(dir.join("notes.txt"), "not a trace").unwrap();
    let path = dir.to_str().unwrap();
    let per_thread = |sim: &mut Simulation| -> Vec<u64> {
        let st = sim.run().unwrap();
        st.cores.iter().flat_map(|c| c.threads.iter().map(|t| t.insts)).collect()
    };
    let cfg = preset("simpipe-mt").unwrap();
    let mut sim = Simulation::from_trace_path(cfg.clone(), path, 0).unwrap();
    assert_eq!(per_thread(&mut sim), [rows.len() as u64, 300, 17, 40]);
    // Fewer traces than hardware threads: the traces are reused in order.
    std::fs::remove_file(dir.join("histtab_tid_10_ctr_0.csv")).unwrap();
    let mut sim = Simulation::from_trace_path(cfg.clone(), path, 0).unwrap();
    assert_eq!(per_thread(&mut sim), [rows.len() as u64, 300, 17, rows.len() as u64]);
    // `max_insts` limits each thread's trace.
    let mut sim = Simulation::from_trace_path(cfg.clone(), path, 100).unwrap();
    assert_eq!(per_thread(&mut sim), [100, 100, 17, 100]);
    // More traces than hardware threads is an error, not a silent drop.
    write("histtab_tid_3_ctr_0.csv", 5);
    write("histtab_tid_4_ctr_0.csv", 5);
    let err = Simulation::from_trace_path(cfg, path, 0).err().expect("5 traces on 4 threads").to_string();
    assert!(err.contains("5 thread traces") && err.contains("4 hardware threads"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn smarts_sampling_matches_full_detail() {
    // A program with two distinct phases (compute-bound then memory-bound),
    // so the estimate must average correctly across phases.
    let src = r#"
.text
_start:
    li t6, 60000
compute:
    mul a1, a1, a2
    addi a3, a3, 1
    addi a4, a4, 2
    xor a5, a5, a3
    addi t6, t6, -1
    bnez t6, compute
    li s0, 0x40000000
    li s1, 0x3ffffc0
    li s2, 6364136223846793005
    li a0, 99
    li t6, 30000
memory:
    mul a0, a0, s2
    addi a0, a0, 1
    srli t0, a0, 20
    and t0, t0, s1
    add t0, t0, s0
    ld t1, 0(t0)
    add a6, a6, t1
    addi t6, t6, -1
    bnez t6, memory
    li a0, 0
    li a7, 93
    ecall
"#;
    let cfg = preset("ooo-medium").unwrap();
    let full = run(cfg.clone(), src);
    let mut sc = cfg;
    sc.sim.sampling.unit_insts = 2000;
    sc.sim.sampling.detail_warmup_insts = 1000;
    sc.sim.sampling.interval_insts = 20_000;
    let mut sim = Simulation::new(sc, &Program::RiscvAsm(src.into()), &[]).unwrap();
    let s = sim.run_sampled().unwrap();
    assert_eq!(s.total_insts, full.insts, "sampling must execute the whole program");
    assert!(s.units >= 20, "units {}", s.units);
    let ipc = s.ipc_estimate.expect("enough units for an estimate");
    let err = (ipc - full.ipc).abs() / full.ipc;
    assert!(err < 0.06, "sampled IPC {ipc} vs full {} (err {:.1}%)", full.ipc, err * 100.0);
    assert!(s.rel_error_95.unwrap() > 0.0);
    assert!(s.warning().is_none());
}

#[test]
fn smarts_sampling_stops_at_max_insts() {
    // A loop far longer than the limit: sampling stops at `max_insts`
    // (detailed and warmed instructions together), as a detailed run does.
    let src = r#"
.text
_start:
    li t6, 1000000
loop:
    addi a3, a3, 1
    xor a5, a5, a3
    addi t6, t6, -1
    bnez t6, loop
    li a0, 0
    li a7, 93
    ecall
"#;
    let mut cfg = preset("inorder-scalar").unwrap();
    cfg.sim.max_insts = 100_000;
    cfg.sim.sampling.unit_insts = 1000;
    cfg.sim.sampling.detail_warmup_insts = 500;
    cfg.sim.sampling.interval_insts = 7_000;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap();
    let s = sim.run_sampled().unwrap();
    assert_eq!(s.total_insts, 100_000);
    assert_eq!(s.detailed.stop_reason, "max_insts reached");
    assert!(s.units >= 10, "units {}", s.units);
}

// ---------------------------------------------------------------------------
// Regression tests for the CPU accuracy review.
// ---------------------------------------------------------------------------

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Independent DRAM misses in a dependent chain (memory-latency bound).
const MISS_CHAIN: &str = r#"
.text
_start:
    li s0, 0x40000000
    li s1, 0x3ffffc0
    li s2, 6364136223846793005
    li s3, 1442695040888963407
    li a0, 12345
    li t6, 300
1:  mul a0, a0, s2
    add a0, a0, s3
    srli t0, a0, 20
    and t0, t0, s1
    add t0, t0, s0
    ld t1, 0(t0)
    add a0, a0, t1
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;

const FENCE_LOOP: &str = r#"
.text
_start:
    li t6, 5000
1:  addi a1, a1, 1
    fence
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;

#[test]
fn inorder_mt_threads_do_not_block_each_other() {
    // Finding 1: a serializing op on thread B must not wait for thread A's misses.
    let mut cfg = preset("inorder-dual").unwrap();
    let a = run(cfg.clone(), MISS_CHAIN).cycles;
    let b = run(cfg.clone(), FENCE_LOOP).cycles;
    cfg.inorder.threads = 2;
    let progs = [Program::RiscvAsm(MISS_CHAIN.into()), Program::RiscvAsm(FENCE_LOOP.into())];
    let both = Simulation::new_multi(cfg, &progs, &[]).unwrap().run().unwrap().cycles;
    let max = a.max(b) as f64;
    assert!((both as f64) < max * 1.10, "together {both} vs standalone {a} / {b}: should be ~max, not sum");
}

fn stats_fingerprint(st: &SimStats) -> String {
    let c = &st.cores[0];
    // The activity counters (utilization views) and the cache statistics
    // (MSHR occupancy) must be exact under idle skipping too.
    let caches: Vec<_> = st.caches.iter().map(|c| &c.stats).collect();
    serde_json::to_string(&(
        (st.cycles, st.insts, &c.topdown, &c.stalls, &c.bpred, c.loads, c.stores, c.store_forwards),
        (&c.activity, &c.fu_busy, &caches, &st.dram),
    ))
    .unwrap()
}

#[test]
fn idle_skipping_never_changes_statistics() {
    // Finding 2: skipped idle cycles must be accounted exactly like simulated ones.
    let store_stream = r#"
.text
_start:
    li s0, 0x40000000
    li s1, 0x3ffffc0
    li s2, 6364136223846793005
    li s3, 1442695040888963407
    li a0, 12345
    li t6, 2000
1:  mul a0, a0, s2
    add a0, a0, s3
    srli t0, a0, 20
    and t0, t0, s1
    add t0, t0, s0
    sd t6, 0(t0)
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;
    let branchy = r#"
.text
_start:
    li a0, 88172645463325252
    li t6, 3000
1:  slli t0, a0, 13
    xor a0, a0, t0
    srli t0, a0, 7
    xor a0, a0, t0
    slli t0, a0, 17
    xor a0, a0, t0
    andi t1, a0, 1
    beqz t1, 2f
    div a2, a2, t6
2:  addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;
    for (name, src) in [
        ("store stream", store_stream),
        ("miss chain", MISS_CHAIN),
        ("branchy", branchy),
        ("store buffer overlap", SB_OVERLAP),
        ("violations", &violations()),
    ] {
        // Two coarse-grained threads exercise the switch quantum and penalty.
        let mut coarse = preset("inorder-dual").unwrap();
        coarse.inorder.threads = 2;
        coarse.inorder.thread_policy = ThreadPolicy::Coarse;
        coarse.inorder.switch_quantum = 50;
        coarse.inorder.switch_penalty = 3;
        let mut commit = preset("ooo-small").unwrap();
        commit.bpred.update_at = UpdateAt::Commit;
        let configs = [
            ("ooo-medium", preset("ooo-medium").unwrap()),
            ("ooo-large", preset("ooo-large").unwrap()),
            ("ooo-small commit-time training", commit),
            ("inorder-dual", preset("inorder-dual").unwrap()),
            ("inorder-dual coarse MT", coarse),
        ];
        for (p, cfg) in configs {
            let skip = run(cfg.clone(), src);
            // Reference: every core ticked every cycle, in small steps.
            let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap();
            sim.set_idle_skip(false);
            while sim.step(1).unwrap() {}
            let exact = sim.stats();
            assert_eq!(stats_fingerprint(&skip), stats_fingerprint(&exact), "{name} on {p}");
        }
    }
}

/// A ready micro-op waiting for a functional unit with an issue interval
/// wakes when the unit frees up, whatever its class: idle skipping jumped
/// past that cycle to the next completion (here a cache miss), doubling the
/// run time when a non-divider pool had an `interval`.
#[test]
fn idle_skipping_waits_for_functional_unit_intervals() {
    let src = r#"
.text
_start:
    li s0, 0x40000000
    li t6, 50
    li a1, 3
1:  ld a0, 0(s0)
    mul a2, a1, a1
    mul a3, a1, a1
    mul a4, a1, a1
    mul a5, a1, a1
    mul a6, a1, a1
    mul a7, a1, a1
    add a0, a0, a2
    li t0, 4096
    add s0, s0, t0
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;
    let mut ooo = preset("ooo-medium").unwrap();
    let mul = ooo.ooo.fus.iter_mut().find(|p| p.name == "mul").unwrap();
    mul.ops = vec![FuOp { class: OpClass::IntMul, latency: 1, pipelined: true, interval: 6 }];
    let mut inorder = preset("inorder-dual").unwrap();
    let mul = inorder.inorder.fus.iter_mut().find(|p| p.name == "mul").unwrap();
    mul.ops = vec![FuOp { class: OpClass::IntMul, latency: 1, pipelined: true, interval: 6 }];
    for cfg in [ooo, inorder] {
        let skip = run(cfg.clone(), src);
        let mut sim = Simulation::new(cfg.clone(), &Program::RiscvAsm(src.into()), &[]).unwrap();
        sim.set_idle_skip(false);
        let exact = sim.run().unwrap();
        assert_eq!(stats_fingerprint(&skip), stats_fingerprint(&exact), "{}", cfg.name);
    }
}

/// sqrtsd chain head followed by 12 integer ops: the window is limited by the
/// physical integer registers, so per-uop register cost shows in ROB occupancy.
const X86_ADD_FLAGS: &str = "31c0b9d0070000f20f51c04883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c301ffc975c831c0c3";
const X86_LEA_NOFLAGS: &str = "31c0b9d0070000f20f51c0488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01488d5b01ffc975c831c0c3";
/// 12 inc vs 12 add-immediate over 6 registers.
const X86_INC: &str =
    "b9d007000048ffc048ffc248ffc348ffc648ffc748ffc548ffc048ffc248ffc348ffc648ffc748ffc5ffc975d831c0c3";
const X86_ADD6: &str = "b9d00700004883c0014883c2014883c3014883c6014883c7014883c5014883c0014883c2014883c3014883c6014883c7014883c501ffc975cc31c0c3";

fn run_x86(cfg: SimConfig, code: &str) -> SimStats {
    Simulation::new(cfg, &Program::X86Code(hex(code)), &[]).unwrap().run().unwrap()
}

/// x86 `int3` ends a timed run as SIGTRAP (exit status 133), as RISC-V
/// `ebreak` does, on both core models.
#[test]
fn x86_int3_ends_a_timed_run_with_sigtrap() {
    // mov eax, 7; int3; mov eax, 9; ret
    let code = "b807000000ccb809000000c3";
    for name in ["ooo-medium", "inorder-scalar"] {
        let st = run_x86(preset(name).unwrap(), code);
        assert_eq!(st.exit_code, Some(133), "{name}: {}", st.stop_reason);
        assert_eq!(st.insts, 2, "{name}");
    }
    let src = ".text\n_start:\n  li a0, 1\n  ebreak\n".to_string();
    let st = Simulation::new(preset("ooo-medium").unwrap(), &Program::RiscvAsm(src), &[]).unwrap().run().unwrap();
    assert_eq!(st.exit_code, Some(133));
}

#[test]
fn x86_flags_share_the_result_register() {
    // Finding 4: `add` (writes GPR + RFLAGS) must cost one physical register,
    // like `lea` (no flags).
    let cfg = preset("ooo-medium").unwrap();
    let add = run_x86(cfg.clone(), X86_ADD_FLAGS).cores[0].avg_rob_occupancy;
    let lea = run_x86(cfg, X86_LEA_NOFLAGS).cores[0].avg_rob_occupancy;
    assert!((add - lea).abs() / lea < 0.05, "ROB occupancy add {add:.1} vs lea {lea:.1}");
}

#[test]
fn x86_inc_dec_have_no_false_flag_dependency() {
    // Finding 5: 12 independent incs on 6 registers run like add-immediate.
    let cfg = preset("ooo-medium").unwrap();
    let inc = run_x86(cfg.clone(), X86_INC);
    let add = run_x86(cfg, X86_ADD6);
    assert!(inc.ipc > 0.75 * add.ipc, "inc ipc {} vs add ipc {}", inc.ipc, add.ipc);
    assert!(inc.ipc > 2.0, "inc ipc {}", inc.ipc);
}

#[test]
fn replay_does_not_retrain_predictors() {
    // Finding 6: a memory-order violation inside a called function must not
    // double-push/pop the RAS or count branches twice.
    let src = r#"
.text
_start:
    addi sp, sp, -64
    li t3, 0
    li t4, 1
    call outer
    li a0, 0
    li a7, 93
    ecall
outer:
    addi sp, sp, -16
    sd ra, 8(sp)
    li s1, 200
1:  call f
    addi s1, s1, -1
    bnez s1, 1b
    ld ra, 8(sp)
    addi sp, sp, 16
    ret
f:
    div t2, t3, t4
    add t5, sp, t2
    sd s1, 0(t5)
    ld a2, 0(sp)
    ret
"#;
    let mut ss = preset("ooo-medium").unwrap();
    ss.ooo.mem_dep = MemDepPolicy::StoreSets;
    let mut cons = ss.clone();
    cons.ooo.mem_dep = MemDepPolicy::Conservative;
    let a = run(ss, src);
    let b = run(cons, src);
    assert!(a.cores[0].stalls.memory_order_violations > 0, "the test needs at least one violation");
    assert_eq!(a.cores[0].bpred.branches, b.cores[0].bpred.branches);
    assert_eq!(a.cores[0].bpred.return_mispredicts, 0);
    assert_eq!(a.cores[0].loads, b.cores[0].loads, "loads are counted once, at commit");
}

#[test]
fn cold_not_taken_branches_are_free() {
    // Finding 7: a never-taken branch missing in the BTB falls through at
    // fetch; no predictor may charge a mispredict for it.
    let mut src = String::from(".text\n_start:\n");
    for i in 0..500 {
        src.push_str(&format!("    bne x0, x0, e{i}\ne{i}:\n    addi a1, a1, 1\n"));
    }
    src.push_str("    li a0, 0\n    li a7, 93\n    ecall\n");
    for kind in [DirKind::Tage, DirKind::Gshare, DirKind::Bimodal, DirKind::Tournament] {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.bpred.kind = kind;
        let st = run(cfg, &src);
        assert_eq!(st.cores[0].bpred.cond_mispredicts, 0, "{kind:?}");
    }
}

#[test]
fn sampled_statistics_cover_detailed_windows_only() {
    // Finding 8: functional warming must not leak into the reported stats.
    let src = looped("  andi t0, t6, 3\n  beqz t0, 2f\n  addi a1, a1, 1\n2:\n", 200_000, "");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.sampling.unit_insts = 2000;
    cfg.sim.sampling.detail_warmup_insts = 500;
    cfg.sim.sampling.interval_insts = 50_000;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src), &[]).unwrap();
    let s = sim.run_sampled().unwrap();
    let d = &s.detailed;
    assert!(d.insts < s.total_insts / 10, "detailed {} of {}", d.insts, s.total_insts);
    // At most one branch per ~2 instructions in this loop.
    assert!(
        d.cores[0].bpred.branches * 2 <= d.insts + 1000,
        "branches {} insts {}",
        d.cores[0].bpred.branches,
        d.insts
    );
}

#[test]
fn inorder_fetch_is_pipelined() {
    // Finding 9: with I-cache hits, a longer L1I latency adds pipeline depth,
    // not a throughput limit.
    let regs = ["a1", "a2", "a3", "a4", "a5", "a6"];
    let body: String = (0..30).map(|i| format!("  addi {r}, {r}, 1\n", r = regs[i % 6])).collect();
    let src = looped(&body, 1000, "");
    for p in ["inorder-scalar", "inorder-dual"] {
        let mut c1 = perfect(p);
        c1.mem.l1i.hit_latency = 1;
        let mut c3 = c1.clone();
        c3.mem.l1i.hit_latency = 3;
        let (a, b) = (run(c1, &src).ipc, run(c3, &src).ipc);
        assert!((a - b).abs() / a < 0.02, "{p}: ipc {a} at L1I=1 vs {b} at L1I=3");
    }
}

#[test]
fn store_forwarding_costs_about_an_l1_hit() {
    // Finding 10: load -> addi -> store through memory. With store sets the
    // load waits for the store, then forwards in AGU + store_forward_latency:
    // period = 1 (AGU) + store_forward_latency + 1 (addi) cycles per iteration.
    let body = "  ld a0, 0(sp)\n  addi a0, a0, 1\n  sd a0, 0(sp)\n";
    let src = looped(body, 2000, "  addi sp, sp, -64\n  sd x0, 0(sp)");
    let cfg = preset("ooo-medium").unwrap();
    let expect = 2.0 + cfg.ooo.store_forward_latency as f64;
    let st = run(cfg, &src);
    let per_iter = st.cycles as f64 / 2000.0;
    assert!((per_iter - expect).abs() <= 0.5, "cycles/iteration {per_iter}, expected about {expect}");
}

// ---------------------------------------------------------------------------
// Regression tests for the accuracy and correctness audit.
// ---------------------------------------------------------------------------

/// examples/riscv/pointer_chase.s used to run for tens of minutes (and
/// gigabytes of memory) on presets with an L3: DRAM activates were checked in
/// booking order, so the backlog grew without bound. In-order cores had no
/// store buffer and built an unbounded MSHR backlog. Every preset must now
/// finish quickly and commit exactly the functional instruction count.
#[test]
fn pointer_chase_example_finishes_on_every_preset() {
    let src = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/riscv/pointer_chase.s"));
    let functional = {
        let p = assemble(src).unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        run_functional(&mut fe, u64::MAX).unwrap()
    };
    for (name, _) in simpipe_core::config::PRESETS {
        let t = std::time::Instant::now();
        let st = run(preset(name).unwrap(), src);
        let threads = st.cores[0].threads.len() as u64;
        assert_eq!(st.insts, functional * threads, "{name}");
        // 20,000 dependent hops: at most a few hundred cycles each.
        assert!(st.cycles < 20_000 * 400, "{name}: {} cycles", st.cycles);
        assert!(t.elapsed().as_secs() < 60, "{name}: took {:?}", t.elapsed());
    }
}

/// Load-to-use latency of the in-order presets: a dependent chain of L1 hits.
#[test]
fn inorder_load_to_use_latency() {
    let src = |k: usize| {
        looped(&repeat("ld a0, 0(a0)", k), N, "  la a0, cell\n  sd a0, 0(a0)\n")
            .replace(".text\n", ".data\ncell: .dword 0\n.text\n")
    };
    for (name, expect) in [("inorder-scalar", 2.0), ("inorder-dual", 3.0)] {
        // The difference between 16 and 8 chained loads removes loop overhead.
        let c8 = run(preset(name).unwrap(), &src(8)).cycles as f64;
        let c16 = run(preset(name).unwrap(), &src(16)).cycles as f64;
        let per_load = (c16 - c8) / (8.0 * N as f64);
        assert!((per_load - expect).abs() < 0.05, "{name}: {per_load} cycles per load, expected {expect}");
    }
}

/// An atomic performs at the ROB head only after older stores have drained
/// from the store buffer, so a store miss before every AMO serializes them.
#[test]
fn ooo_atomics_wait_for_the_store_buffer() {
    let setup = "  li s0, 0x30000000\n  li s1, 0x40000000\n  li a2, 1\n";
    let body = |second: &str| format!("  sd a2, 0(s1)\n  li t0, 4096\n  add s1, s1, t0\n  {second}\n");
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
    let n = 400;
    let amo = run(cfg.clone(), &looped(&body("amoadd.d a1, a2, (s0)"), n, setup));
    let load = run(cfg, &looped(&body("ld a1, 0(s0)"), n, setup));
    let (pa, pl) = (amo.cycles as f64 / n as f64, load.cycles as f64 / n as f64);
    // Each store misses to DRAM (~150+ cycles); only the AMO waits for it.
    assert!(pa > 120.0, "AMO did not wait for the store buffer: {pa} cycles/iteration");
    assert!(pa > 2.0 * pl, "AMO {pa} vs load {pl} cycles/iteration");
}

/// SMARTS sampling must keep sampling until every thread has ended.
#[test]
fn sampling_runs_until_every_thread_ends() {
    let count = |src: &str| {
        let p = assemble(src).unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        run_functional(&mut fe, u64::MAX).unwrap()
    };
    let (s1, s2) = (looped("  addi a0, a0, 1", 2_000, ""), looped("  addi a0, a0, 1", 60_000, ""));
    let expect = count(&s1) + count(&s2);
    let (short, long) = (Program::RiscvAsm(s1), Program::RiscvAsm(s2));
    let mut cfg = preset("inorder-dual").unwrap();
    cfg.inorder.threads = 2;
    cfg.sim.sampling.unit_insts = 1000;
    cfg.sim.sampling.detail_warmup_insts = 0;
    cfg.sim.sampling.interval_insts = 10_000;
    let mut sim = Simulation::new_multi(cfg, &[short, long], &[]).unwrap();
    let s = sim.run_sampled().unwrap();
    assert_eq!(s.total_insts, expect, "sampling stopped early");
    assert!(s.units >= 10, "only {} units", s.units);
}

/// Standard input, the default environment and hart IDs (through `getcpu`)
/// reach the program.
#[test]
fn stdin_env_and_hart_ids_reach_the_program() {
    // Echo stdin, then print the first environment string.
    let src = "
.data
buf: .space 64
.text
_start:
  ld t0, 0(sp)
  addi t0, t0, 2
  slli t0, t0, 3
  add t0, t0, sp
  ld s1, 0(t0)
  li a0, 0
  la a1, buf
  li a2, 64
  li a7, 63
  ecall
  mv a2, a0
  li a0, 1
  la a1, buf
  li a7, 64
  ecall
  mv a1, s1
  li a2, 0
len:
  add t1, a1, a2
  lbu t1, 0(t1)
  beqz t1, out
  addi a2, a2, 1
  j len
out:
  li a0, 1
  li a7, 64
  ecall
  addi sp, sp, -16
  mv a0, sp
  li a1, 0
  li a2, 0
  li a7, 168
  ecall
  lw a0, 0(sp)
  li a7, 93
  ecall
";
    let io = simpipe_core::sim::RunIo { env: vec!["FOO=1".into()], stdin: b"hello|".to_vec(), ..Default::default() };
    let mut cfg = preset("inorder-scalar").unwrap();
    cfg.inorder.threads = 2;
    let mut sim = Simulation::new_io(cfg, &[Program::RiscvAsm(src.into())], &[], &io).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(sim.output(), "hello|PATH=/usr/bin:/bin");
    let codes: Vec<_> = st.cores[0].threads.iter().map(|t| t.exit_code).collect();
    assert_eq!(codes, vec![Some(0), Some(1)], "getcpu must differ per hardware thread");
    assert_eq!(
        simpipe_core::sim::guest_env(&["HOME=/root".into(), "FOO=1".into()]),
        ["PATH=/usr/bin:/bin", "HOME=/root", "LANG=C", "FOO=1"]
    );
}

/// Unimplemented syscalls are counted in the statistics, or stop the run in
/// strict mode.
#[test]
fn unimplemented_syscalls_are_reported() {
    let src = ".text\n_start:\n  li a7, 4242\n  ecall\n  ecall\n  li a0, 0\n  li a7, 93\n  ecall\n";
    let st = run(perfect("ooo-small"), src);
    assert_eq!(st.unknown_syscalls.get(&4242), Some(&2));
    let mut cfg = perfect("ooo-small");
    cfg.sim.strict_syscalls = true;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap();
    let e = sim.run().unwrap_err().to_string();
    assert!(e.contains("syscall 4242"), "{e}");
}

/// Streaming copy on the GPU (one load and one store per thread): cycles
/// must grow with N and stay close to the DRAM bandwidth bound. Before the
/// DRAM fixes, N = 524,288 took longer than N = 786,432 and some sizes never
/// finished.
#[test]
fn gpu_streaming_copy_scales_with_size() {
    use simpipe_core::gpu::Gpu;
    let k = Gpu::assemble(
        "
.kernel copy
    ld.arg r0, [0]
    ld.arg r1, [1]
    mov r4, %wgid.x
    mov r5, %wgsize.x
    mov r6, %lid.x
    mad.u32 r7, r4, r5, r6
    shl r8, r7, 2
    add r9, r0, r8
    add r11, r1, r8
    ld.global.u32 r12, [r9]
    st.global.u32 [r11], r12
    exit
",
    )
    .unwrap();
    let mut prev = 0u64;
    for step in 1..=16u64 {
        let n = step * 65_536;
        let mut g = Gpu::from_preset("edu-small").unwrap();
        let peak: f64 = g.cfg.dram.bytes_per_cycle * g.cfg.dram.channels as f64;
        let (a, b) = (g.alloc(4 * n), g.alloc(4 * n));
        let s = g.launch(&k, [(n / 256) as u32, 1, 1], [256, 1, 1], &[a as u32, b as u32]).unwrap();
        let bound = (8 * n) as f64 / peak;
        assert!(s.cycles as f64 >= bound, "N={n}: faster than the DRAM bound");
        // Within 1.8x (the claim in the accuracy guide; up to 1.76x
        // measured): the L2's dirty lines go to DRAM through a bounded write
        // queue, a fill waiting for the write-back it causes, so reads and
        // writes share the bus with their turnarounds, as on real memory
        // controllers.
        assert!((s.cycles as f64) < 1.8 * bound + 2000.0, "N={n}: {} cycles vs bound {bound}", s.cycles);
        assert!(s.cycles as f64 >= 0.85 * prev as f64, "N={n}: {} cycles after {prev}", s.cycles);
        prev = s.cycles;
    }
}

// ---------------------------------------------------------------------------
// Regression tests for the out-of-order core validation.
// ---------------------------------------------------------------------------

/// A store that misses (its store-buffer entry drains late) followed by a
/// partially overlapping store/load pair that hits: the load waits for an
/// entry behind the oldest one in the store buffer.
const SB_OVERLAP: &str = r#"
.text
_start:
    addi sp, sp, -64
    li s0, 0x40000000
    li s1, 4160
    li t6, 400
1:  sd t6, 0(s0)
    add s0, s0, s1
    sw t6, 0(sp)
    ld a2, 0(sp)
    add a3, a3, a2
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;

/// Twenty static store/load pairs that each violate once before the store
/// sets learn them, with a forwarded load younger than every violating load.
fn violations() -> String {
    let pair = "  div t2, t3, t4\n  add t5, sp, t2\n  sd a1, 0(t5)\n  ld a2, 0(sp)\n  sd a3, 8(sp)\n  ld a4, 8(sp)\n";
    looped(&pair.repeat(20), 50, "  addi sp, sp, -64\n  li t3, 0\n  li t4, 1")
}

/// Independent ALU operations on a wide back end with a minimal fetch
/// buffer: instructions in flight through the frontend pipeline occupy its
/// latches, not the fetch buffer, so throughput is the fetch width.
#[test]
fn ooo_fetch_buffer_excludes_the_frontend_pipeline() {
    let regs = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"];
    let body: String = (0..4).flat_map(|_| regs.iter()).map(|r| format!("  addi {r}, {r}, 1\n")).collect();
    let mut cfg = perfect("ooo-medium");
    let o = &mut cfg.ooo;
    (o.fetch_width, o.fetch_buffer, o.frontend_latency, o.fetch_block_bytes, o.max_taken_per_cycle) =
        (4, 4, 5, 1024, 4);
    (o.rename_width, o.issue_width, o.commit_width) = (8, 8, 8);
    o.fus[0].count = 8;
    // Before the fix the fetch buffer also held the 5 frontend stages:
    // IPC = fetch_buffer / frontend_latency = 0.8.
    let per_iter = |n: u32| run(cfg.clone(), &looped(&body, n, "")).cycles as f64;
    let ipc = 66.0 * 1000.0 / (per_iter(1500) - per_iter(500));
    assert!((ipc - 4.0).abs() < 0.02, "ipc {ipc}, expected the fetch width (4)");
}

/// The store buffer writes `store_drain_width` stores per cycle: 16
/// independent stores per iteration run at min(store units, drain width).
#[test]
fn ooo_store_buffer_drain_width() {
    let body: String = (0..16).map(|i| format!("  sd a{}, {}(sp)\n", i % 8, 8 * i)).collect();
    let src = |n| looped(&body, n, "  addi sp, sp, -256");
    for (drain, expect) in [(1, 1.0), (2, 2.0)] {
        let mut cfg = perfect("ooo-large");
        cfg.ooo.store_drain_width = drain;
        let c = run(cfg.clone(), &src(1500)).cycles - run(cfg, &src(500)).cycles;
        let per_cycle = 16.0 * 1000.0 / c as f64;
        assert!((per_cycle - expect).abs() < 0.02, "drain width {drain}: {per_cycle} stores/cycle");
    }
    assert_eq!(preset("ooo-large").unwrap().ooo.store_drain_width, 2, "ooo-large has two store pipes");
}

/// A loop of 768 direct jumps 4 bytes apart fits a 1024-entry BTB. The set
/// index used to drop the always-zero PC bit 1 of such code, so only half
/// the sets were used and every jump missed.
#[test]
fn btb_uses_every_set_for_aligned_code() {
    let src = |iters: u32| {
        let mut s = format!(".text\n_start:\n  li t6, {iters}\nloop:\n");
        for i in 0..768 {
            s.push_str(&format!("  j k{i}\nk{i}:\n"));
        }
        s + "  addi t6, t6, -1\n  beqz t6, done\n  j loop\ndone:\n  li a0, 0\n  li a7, 93\n  ecall\n"
    };
    let mut cfg = perfect("ooo-medium");
    cfg.bpred.btb_entries = 1024;
    let misses = |n| run(cfg.clone(), &src(n)).cores[0].bpred.btb_misses;
    let per_iter = (misses(60) - misses(20)) as f64 / 40.0;
    assert!(per_iter < 2.0, "{per_iter} BTB misses per iteration of 770 branches");
}

/// load -> addi -> store through memory, where the store does not cover the
/// load (forwarding fails): the load waits until the store has written the
/// L1D from the store buffer, then reads it. Period = store (1) + L1D write +
/// AGU (1) + L1D read + addi (1); a covering store forwards in
/// 2 + store_forward_latency cycles.
#[test]
fn partial_store_overlap_waits_for_the_store_buffer() {
    let setup = "  addi sp, sp, -64\n  sd x0, 0(sp)";
    for name in ["ooo-medium", "ooo-large"] {
        let cfg = preset(name).unwrap();
        let l1 = cfg.mem.l1d.hit_latency as f64;
        let per_iter = |store: &str| {
            let body = format!("  ld a0, 0(sp)\n  addi a0, a0, 1\n  {store}\n");
            let c = |n| run(cfg.clone(), &looped(&body, n, setup)).cycles;
            (c(3000) - c(1000)) as f64 / 2000.0
        };
        let partial = per_iter("sw a0, 0(sp)");
        let expect = 3.0 + 2.0 * l1;
        assert!((partial - expect).abs() < 0.05, "{name}: partial overlap {partial} cycles, expected {expect}");
        let misaligned = per_iter("sd a0, 4(sp)");
        assert!((misaligned - expect).abs() < 0.05, "{name}: misaligned {misaligned} cycles, expected {expect}");
        let full = per_iter("sd a0, 0(sp)");
        let fwd = 2.0 + cfg.ooo.store_forward_latency as f64;
        assert!((full - fwd).abs() < 0.05, "{name}: forwarding {full} cycles, expected {fwd}");
    }
}

/// Store forwards are counted for committed loads only: loads squashed by a
/// memory-order violation and re-executed used to be counted twice.
#[test]
fn store_forwards_are_counted_at_commit() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.ooo.mem_dep = MemDepPolicy::StoreSets;
    let st = run(cfg, &violations());
    let c = &st.cores[0];
    assert!(c.stalls.memory_order_violations >= 20, "violations {}", c.stalls.memory_order_violations);
    assert!(c.store_forwards <= c.loads, "forwards {} > committed loads {}", c.store_forwards, c.loads);
    assert!(c.store_forwards >= c.loads * 9 / 10, "forwards {} of {} loads", c.store_forwards, c.loads);
}

// ---------------------------------------------------------------------------
// Regression tests for the in-order and multithreaded core validation.
// ---------------------------------------------------------------------------

/// Cycles per block of `op` followed by `d - 1` independent ALU fillers, so
/// `op` depends on itself at distance `d` (loop overhead cancels out).
fn raw_block_cycles(cfg: &SimConfig, op: &str, d: usize, setup: &str) -> f64 {
    let fill = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11"];
    let src = |m: usize| {
        let mut body = String::new();
        for k in 0..m {
            body += &format!("  {op}\n");
            for i in 0..d - 1 {
                let r = fill[(k * (d - 1) + i) % fill.len()];
                body += &format!("  addi {r}, {r}, 1\n");
            }
        }
        looped(&body, 300, setup).replace(".text\n", ".data\ncell: .dword 0\n.text\n")
    };
    let c = |m| run(cfg.clone(), &src(m)).cycles as f64;
    (c(16) - c(8)) / (8.0 * 300.0)
}

/// RAW hazards on the scalar in-order core: a consumer at distance `d` from
/// its producer stalls exactly `latency - d` cycles (none when d >= latency).
/// Without the bypass network results are read after `execute_stages`.
#[test]
fn inorder_raw_stalls_are_latency_minus_distance() {
    let cfg = perfect("inorder-scalar");
    let l2u = 1 + cfg.mem.l1d.hit_latency as usize;
    let ops: [(&str, usize, &str); 5] = [
        ("addi a0, a0, 1", 1, ""),
        ("ld a0, 0(a0)", l2u, "  la a0, cell\n  sd a0, 0(a0)"),
        ("mul a0, a0, a1", 3, "  li a1, 1"),
        ("fadd.d fa0, fa0, fa1", 3, ""),
        ("fmul.d fa0, fa0, fa1", 4, ""),
    ];
    let mut nofwd = cfg.clone();
    nofwd.inorder.forwarding = false;
    let stages = nofwd.inorder.execute_stages as usize;
    for (op, lat, setup) in ops {
        for d in 1..=5 {
            let got = raw_block_cycles(&cfg, op, d, setup);
            assert!(
                (got - lat.max(d) as f64).abs() < 0.01,
                "`{op}` at distance {d}: {got} cycles, expected {}",
                lat.max(d)
            );
            let got = raw_block_cycles(&nofwd, op, d, setup);
            let want = lat.max(stages).max(d) as f64;
            assert!((got - want).abs() < 0.01, "no bypass: `{op}` at distance {d}: {got} cycles, expected {want}");
        }
    }
    // The non-pipelined divider is a structural hazard at any distance.
    for d in [1, 4] {
        let got = raw_block_cycles(&cfg, "div a0, a0, a1", d, "  li a1, 1\n  li a0, 7");
        assert!((got - 18.0).abs() < 0.01, "div at distance {d}: {got}");
    }
}

/// Without prediction every taken branch waits for resolution: the next
/// instruction issues `branch_resolve_stage + mispredict_penalty + L1I hit`
/// cycles after the branch.
#[test]
fn inorder_taken_branch_cost_without_prediction() {
    let body = "  addi s1, s1, 1\n  addi s2, s2, 1\n  addi s3, s3, 1\n  addi s4, s4, 1\n";
    for (rs, pen) in [(1, 0), (2, 1), (4, 3)] {
        let mut cfg = perfect("inorder-scalar");
        cfg.inorder.branch_prediction = false;
        cfg.inorder.branch_resolve_stage = rs;
        cfg.inorder.mispredict_penalty = pen;
        let c = |n| run(cfg.clone(), &looped(body, n, "")).cycles as f64;
        let per_iter = (c(2000) - c(1000)) / 1000.0;
        let want = 6.0 + (rs + pen + cfg.mem.l1i.hit_latency - 1) as f64;
        assert!((per_iter - want).abs() < 0.01, "resolve {rs} penalty {pen}: {per_iter}, expected {want}");
    }
}

/// A load fully covered by a store still in the store buffer receives its
/// data by forwarding (load-to-use of an L1 hit) instead of waiting for the
/// store's write-allocate miss; a partially overlapping load waits until the
/// store has written the cache.
#[test]
fn inorder_store_buffer_forwards_covering_loads() {
    let setup = "  li s1, 0x40000000\n  li s2, 4096";
    let n = 400u64;
    for name in ["inorder-scalar", "inorder-dual"] {
        let mut cfg = preset(name).unwrap();
        // Without the stride prefetcher, whose timeliness on the page-stride
        // loads depends on the pipeline's phase, every load really misses.
        cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
        let l2u = 1.0 + cfg.mem.l1d.hit_latency as f64;
        // Each store misses to DRAM (a new page every iteration).
        let full = run(
            cfg.clone(),
            &looped("  sd t6, 0(s1)\n  ld a1, 0(s1)\n  add a3, a3, a1\n  add s1, s1, s2\n", n as u32, setup),
        );
        let c = &full.cores[0];
        assert_eq!(c.store_forwards, n, "{name}: every load forwards");
        assert!((c.avg_load_latency - l2u).abs() < 1e-9, "{name}: forwarded load latency {}", c.avg_load_latency);
        let part = run(
            cfg.clone(),
            &looped("  sw t6, 0(s1)\n  ld a1, 0(s1)\n  add a3, a3, a1\n  add s1, s1, s2\n", n as u32, setup),
        );
        assert_eq!(part.cores[0].store_forwards, 0, "{name}");
        // The partial overlap waits for the store's miss: as slow as a load
        // that misses itself, more than twice the forwarded loop.
        let miss = run(cfg.clone(), &looped("  ld a1, 0(s1)\n  add a3, a3, a1\n  add s1, s1, s2\n", n as u32, setup));
        let (p, f, m) = (part.cycles as f64, full.cycles as f64, miss.cycles as f64);
        assert!(p > 2.0 * f && p > 0.9 * m, "{name}: partial overlap {p} vs forwarded {f} and missing load {m} cycles");
    }
    // L1 hits: ld -> addi -> store, reloaded next iteration. A covering store
    // forwards (period 6 on both presets); a partial one is written to the
    // L1D at issue + 1 + L1D latency, which delays the dual core's reload.
    let setup = "  addi sp, sp, -64\n  sd x0, 0(sp)";
    for (name, full, partial) in [("inorder-scalar", 6.0, 6.0), ("inorder-dual", 6.0, 7.0)] {
        let cfg = preset(name).unwrap();
        let per_iter = |store: &str| {
            let body = format!("  ld a0, 0(sp)\n  addi a0, a0, 1\n  {store}\n");
            let c = |n| run(cfg.clone(), &looped(&body, n, setup)).cycles;
            (c(3000) - c(1000)) as f64 / 2000.0
        };
        assert!((per_iter("sd a0, 0(sp)") - full).abs() < 0.01, "{name}: covering store");
        assert!((per_iter("sw a0, 0(sp)") - partial).abs() < 0.01, "{name}: partial store");
    }
}

/// Fences and atomics wait for the store buffer to drain, as in the
/// out-of-order core: a store miss before each of them serializes the loop.
#[test]
fn inorder_fences_and_atomics_drain_the_store_buffer() {
    let setup = "  li s0, 0x30000000\n  li s1, 0x40000000\n  li a2, 1\n";
    let body = |second: &str| format!("  sd a2, 0(s1)\n  li t0, 4096\n  add s1, s1, t0\n  {second}\n");
    let n = 400;
    for name in ["inorder-scalar", "inorder-dual", "simpipe-mt"] {
        let mut cfg = preset(name).unwrap();
        cfg.mem.perfect = false;
        cfg.inorder.threads = 1;
        cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
        let per = |second: &str| run(cfg.clone(), &looped(&body(second), n, setup)).cycles as f64 / n as f64;
        let (load, amo, fence) = (per("ld a1, 0(s0)"), per("amoadd.d a1, a2, (s0)"), per("fence"));
        // Each store misses to DRAM (~150+ cycles); only the AMO and the fence wait for it.
        assert!(amo > 120.0 && amo > 2.0 * load, "{name}: AMO {amo} vs load {load} cycles/iteration");
        assert!(fence > 120.0 && fence > 2.0 * load, "{name}: fence {fence} vs load {load} cycles/iteration");
    }
}

/// Cycles lost to a full store buffer are memory bound and counted as
/// `store_buffer_full` stalls (they used to be backend-core, uncounted).
#[test]
fn inorder_store_buffer_full_is_memory_bound() {
    let src = r#"
.text
_start:
    li s0, 0x40000000
    li s1, 0x3ffffc0
    li s2, 6364136223846793005
    li a0, 12345
    li t6, 1000
1:  mul a0, a0, s2
    addi a0, a0, 1
    srli t0, a0, 20
    and t0, t0, s1
    add t0, t0, s0
    sd t6, 0(t0)
    addi t6, t6, -1
    bnez t6, 1b
    li a0, 0
    li a7, 93
    ecall
"#;
    let mut cfg = preset("inorder-scalar").unwrap();
    cfg.inorder.store_buffer = 1;
    let st = run(cfg, src);
    let c = &st.cores[0];
    let lost = c.topdown.slots - c.topdown.retiring;
    assert!(
        c.topdown.backend_memory * 10 > lost * 9,
        "backend memory {} of {lost} lost slots",
        c.topdown.backend_memory
    );
    assert!(c.stalls.store_buffer_full * 10 > lost * 9, "store_buffer_full {} of {lost}", c.stalls.store_buffer_full);
}

/// `max_insts` is per thread and exact: wide issue/commit used to overshoot
/// by one, and multithreaded cores stopped on the sum over threads.
#[test]
fn max_insts_is_exact_per_thread() {
    let body: String =
        (1..=7).map(|i| format!("  addi s{i}, s{i}, 1\n")).collect::<String>() + "  ld a2, 0(sp)\n  add a3, a3, a2\n";
    let src = looped(&body, 100_000, "  addi sp, sp, -64");
    for name in ["inorder-scalar", "inorder-dual", "simpipe-mt", "ooo-medium", "ooo-large"] {
        for n in [1000u64, 12_345] {
            let mut cfg = preset(name).unwrap();
            cfg.sim.max_insts = n;
            cfg.sim.warmup_insts = 500;
            let st = Simulation::new(cfg, &Program::RiscvAsm(src.clone()), &[]).unwrap().run().unwrap();
            assert_eq!(st.stop_reason, "max_insts reached", "{name}");
            for t in &st.cores[0].threads {
                assert_eq!(t.insts, n, "{name}: thread {} committed {}", t.tid, t.insts);
            }
        }
    }
}

/// Identical programs on RR and EVENT barrels get equal shares, and the
/// per-thread counts add up to the core's.
#[test]
fn inorder_mt_policies_share_fairly() {
    use simpipe_core::config::ThreadPolicy;
    let body = "  ld a2, 0(sp)\n  add a3, a3, a2\n  mul a4, a4, a1\n  addi s1, s1, 1\n";
    let src = looped(body, 100_000, "  addi sp, sp, -16\n  li a1, 1");
    for (name, threads) in [("simpipe-mt", 4), ("inorder-dual", 3)] {
        for pol in [ThreadPolicy::Rr, ThreadPolicy::Event] {
            let mut cfg = preset(name).unwrap();
            cfg.inorder.threads = threads;
            cfg.inorder.thread_policy = pol;
            cfg.sim.max_cycles = 30_000;
            let st = Simulation::new(cfg, &Program::RiscvAsm(src.clone()), &[]).unwrap().run().unwrap();
            let ti: Vec<u64> = st.cores[0].threads.iter().map(|t| t.insts).collect();
            assert_eq!(ti.iter().sum::<u64>(), st.cores[0].insts, "{name} {pol:?}");
            let (lo, hi) = (*ti.iter().min().unwrap() as f64, *ti.iter().max().unwrap() as f64);
            assert!(lo > 0.99 * hi, "{name} {pol:?}: per-thread instructions {ti:?}");
        }
    }
}

/// Idle skipping (per core, driven by `next_event`) is exact for in-order,
/// multithreaded (multi-programmed) and multi-core runs.
#[test]
fn inorder_idle_skipping_is_exact() {
    let progs = [
        Program::RiscvAsm(MISS_CHAIN.into()),
        Program::RiscvAsm(FENCE_LOOP.into()),
        Program::RiscvAsm(SB_OVERLAP.into()),
    ];
    let cases: [(&str, u32, u32); 5] = [
        ("inorder-scalar", 1, 1),
        ("inorder-dual", 3, 1),
        ("simpipe-mt", 4, 1),
        ("inorder-scalar", 1, 3),
        ("inorder-dual", 2, 2),
    ];
    for (name, threads, cores) in cases {
        let mut cfg = preset(name).unwrap();
        cfg.mem.perfect = false;
        cfg.inorder.threads = threads;
        cfg.cores = cores;
        cfg.inorder.store_buffer = 2;
        let mut sim = Simulation::new_multi(cfg.clone(), &progs, &[]).unwrap();
        let skip = sim.run().unwrap();
        let mut sim = Simulation::new_multi(cfg, &progs, &[]).unwrap();
        sim.set_idle_skip(false);
        while sim.step(1).unwrap() {}
        let exact = sim.stats();
        let key = |st: &SimStats| serde_json::to_string(&(st.cycles, &st.cores, &st.caches, &st.dram)).unwrap();
        let strip = |st: &SimStats| {
            let mut st = st.clone();
            st.host_seconds = 0.0;
            st.kips = 0.0;
            st
        };
        assert_eq!(key(&strip(&skip)), key(&strip(&exact)), "{name} threads {threads} cores {cores}");
    }
}

/// A fetch group never crosses a cache line: with 3-wide fetch (12-byte
/// blocks) the loop below straddles a line boundary inside one block, and
/// both lines must be read from the L1I every iteration.
#[test]
fn inorder_fetch_group_stays_within_a_cache_line() {
    // `li t6` plus 14 nops put the loop at TEXT_BASE + 60, the block [60, 72).
    let src = format!(".text\n_start:\n  li t6, 1000\n{}loop:\n  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n", repeat("nop", 14));
    let mut cfg = preset("inorder-scalar").unwrap();
    cfg.inorder.fetch_width = 3;
    let st = run(cfg, &src);
    let l1i = st.caches.iter().find(|c| c.name == "l1i").unwrap();
    assert!(l1i.stats.accesses >= 2000, "L1I accesses {}", l1i.stats.accesses);
}

/// Hardware threads have private address spaces, like cores: four copies of
/// a DRAM-bound program on one core make four times the misses. The threads'
/// identical virtual addresses used to alias in the shared caches, so the
/// copies merged into each other's misses (DRAM reads stayed at 1x).
#[test]
fn inorder_threads_do_not_alias_in_shared_caches() {
    let stats = |threads: u32| {
        let mut cfg = preset("inorder-dual").unwrap();
        cfg.inorder.threads = threads;
        cfg.sim.warmup_insts = 100;
        // The L2 prefetch throttle adapts to the mix of threads, which would
        // break the exact 4x of prefetch traffic below.
        cfg.mem.l2.as_mut().unwrap().prefetch_throttle = false;
        run(cfg, MISS_CHAIN)
    };
    let (one, four) = (stats(1), stats(4));
    let l1d = |st: &SimStats| st.caches.iter().find(|c| c.name == "l1d").unwrap().stats.misses;
    assert_eq!(l1d(&four), 4 * l1d(&one), "L1D misses");
    assert_eq!(four.dram.reads, 4 * one.dram.reads, "DRAM reads");
}

/// The out-of-order presets' load-to-use latency (AGU + L1D hit) matches
/// their stated core classes: 4 cycles for ooo-medium (mobile performance class) and
/// 5 for ooo-large (modern big-core class).
#[test]
fn ooo_preset_load_to_use_latency() {
    for (name, want) in [("ooo-medium", 4.0), ("ooo-large", 5.0)] {
        let cfg = perfect(name);
        // A pointer chase through one self-referencing word: each load's
        // address depends on the previous load's result.
        let body = "  ld a0, 0(a0)\n";
        let setup = "  addi sp, sp, -64\n  mv a0, sp\n  sd a0, 0(sp)";
        let c = |n| run(cfg.clone(), &looped(&body.repeat(8), n, setup)).cycles;
        let per_load = (c(3000) - c(1000)) as f64 / (2000.0 * 8.0);
        assert!((per_load - want).abs() < 0.05, "{name}: load-to-use {per_load} cycles, expected {want}");
    }
}

/// A loop of `n` direct jumps, each in its own 8-byte slot (n + 1 taken
/// branches per iteration with the back-edge).
fn jump_chain(n: usize, iters: u32) -> String {
    // The counter update leads, so no instruction waits on its neighbour.
    let mut s = format!(".text\n_start:\n  li t6, {iters}\nloop:\n  addi t6, t6, -1\n");
    for i in 0..n {
        s.push_str(&format!("  j k{i}\n  .word 0\nk{i}:\n"));
    }
    s + "  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
}

/// Two-level BTB timing: taken branches that fit the level-0 BTB follow one
/// per cycle; beyond its capacity (LRU, cyclic access) every taken branch
/// waits `btb_bubble` extra cycles. `ideal` never pays a bubble.
#[test]
fn level0_btb_capacity_and_main_btb_bubble() {
    for (model, base) in [("ooo", "ooo-medium"), ("inorder", "inorder-dual")] {
        for bubble in [1u32, 2] {
            let mut cfg = perfect(base);
            cfg.bpred.btb_l0_entries = 16;
            cfg.bpred.btb_bubble = bubble;
            let per_taken = |n: usize| {
                let c = |it| run(cfg.clone(), &jump_chain(n, it)).cycles as f64;
                (c(600) - c(200)) / 400.0 / (n + 1) as f64
            };
            let fits = per_taken(8);
            let spills = per_taken(64);
            assert!((fits - 1.0).abs() < 0.05, "{model} bubble {bubble}: {fits} cycles per taken branch within L0");
            let want = 1.0 + bubble as f64;
            assert!(
                (spills - want).abs() < 0.05,
                "{model} bubble {bubble}: {spills} cycles per taken branch beyond L0"
            );
        }
    }
    let st = run(preset("ideal").unwrap(), &jump_chain(300, 20));
    assert_eq!(st.cores[0].bpred.btb_bubbles, 0, "ideal has no BTB bubbles");
}

/// Minimum misprediction cost: with a static not-taken predictor every taken
/// branch mispredicts, and the loop `beq x0, x0` + `addi` + `bnez` takes
/// 2 * P + 1 cycles per iteration, P being the cycles from fetching a
/// mispredicted branch to fetching its correct successor (the `bnez` waits
/// one cycle for the `addi`). P is pinned to each preset's core class:
/// efficiency class 10 (LLVM scheduling models), mobile performance class 11,
/// modern big-core class 17 (published best case), and for in-order cores
/// P - 1 lost fetch cycles: 2 for a classic 5-stage pipeline resolving in
/// EX, 6 for the embedded application class (4 to 8 in core manuals and
/// LLVM's models).
#[test]
fn mispredict_cost_matches_core_class() {
    let src = |iters| looped("  beq x0, x0, 1f\n1:\n", iters, "");
    for (name, want) in
        [("ooo-small", 10.0), ("ooo-medium", 11.0), ("ooo-large", 17.0), ("inorder-scalar", 3.0), ("inorder-dual", 7.0)]
    {
        let mut cfg = perfect(name);
        cfg.bpred.kind = DirKind::StaticNotTaken;
        let c = |it| run(cfg.clone(), &src(it)).cycles as f64;
        let period = ((c(3000) - c(1000)) / 2000.0 - 1.0) / 2.0;
        let model = match cfg.model {
            CoreModel::Ooo => cfg.ooo.frontend_latency + cfg.ooo.mispredict_penalty + 2,
            CoreModel::InOrder => {
                cfg.inorder.fetch_delay + cfg.inorder.branch_resolve_stage + cfg.inorder.mispredict_penalty + 1
            }
        } as f64;
        assert!((period - model).abs() < 0.01, "{name}: mispredict period {period}, parameters give {model}");
        assert!((period - want).abs() < 0.01, "{name}: mispredict period {period}, core class {want}");
    }
}

/// The in-order fetch reads the L1I through a line buffer: a fetch group in
/// the line fetched last does not access the cache again, so a loop of 32
/// instructions (128 bytes, two or three lines) costs two or three L1I
/// accesses per iteration, not one per fetch group.
#[test]
fn inorder_fetch_reads_the_l1i_once_per_line() {
    let body = repeat("addi a0, a0, 1", 30);
    let iters = 1000u64;
    for name in ["inorder-scalar", "inorder-dual"] {
        let st = run(preset(name).unwrap(), &looped(&body, iters as u32, ""));
        let l1i = &st.caches.iter().find(|c| c.name == "l1i").unwrap().stats;
        assert!((2 * iters..=3 * iters + 20).contains(&l1i.accesses), "{name}: {} L1I accesses", l1i.accesses);
        assert!(l1i.misses <= 8, "{name}: {} L1I misses", l1i.misses);
    }
}

/// The in-order line buffer is shared by the hardware threads. Under
/// `--multithreaded` they share one address space, so a thread can fetch the
/// line another thread's miss is still bringing in: it waits for that miss
/// (as it would merging into the L1I's MSHR) and never gets the line before
/// it arrives. So among fetches of one line, a later fetch never leaves the
/// fetch stage before an earlier one.
#[test]
fn inorder_line_buffer_waits_for_the_line_it_is_filling() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/mt-pthreads");
    let prog = Program::from_file(path).unwrap();
    let mut cfg = preset("inorder-dual").unwrap();
    cfg.inorder.threads = 2;
    cfg.sim.multithreaded = true;
    cfg.sim.max_insts = 300_000;
    cfg.sim.pipeview_capacity = 1 << 20;
    let mut sim = Simulation::new(cfg, &prog, &["mt-pthreads".to_string()]).unwrap();
    let st = sim.run().unwrap();
    let mut recs = sim.pipeview(0);
    assert!(recs.iter().any(|r| r.tid != recs[0].tid), "both hardware threads fetch");
    recs.sort_by_key(|r| (r.pc >> 6, r.stages[0], r.stages[1]));
    let mut shared = 0;
    for w in recs.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.pc >> 6 != b.pc >> 6 || a.stages[0] == b.stages[0] {
            continue;
        }
        shared += (a.tid != b.tid) as u64;
        assert!(
            b.stages[1] >= a.stages[1],
            "line {:#x}: thread {} fetched at {} and decoded at {}, before thread {} fetched at {} and decoded at {} ({} cycles)",
            b.pc >> 6 << 6,
            b.tid,
            b.stages[0],
            b.stages[1],
            a.tid,
            a.stages[0],
            a.stages[1],
            st.cycles
        );
    }
    assert!(shared > 0, "the threads fetch common lines");
}

/// Top-down after a misprediction: until the first instruction fetched
/// after the redirect can issue, lost slots are bad speculation on both
/// core models, never front-end latency. Every iteration of `addi` + `bnez`
/// mispredicts with a static not-taken predictor, so with a perfect memory
/// nearly all lost slots are the misprediction and its refill.
#[test]
fn refill_after_a_misprediction_is_bad_speculation() {
    let src = looped("", 4000, "");
    for name in ["ooo-small", "ooo-medium", "inorder-scalar", "inorder-dual"] {
        let mut cfg = perfect(name);
        cfg.bpred.kind = DirKind::StaticNotTaken;
        let st = run(cfg, &src);
        let td = &st.cores[0].topdown;
        let lost = td.slots - td.retiring;
        // (The rest is the `bnez` waiting for the `addi`: back-end core.)
        assert!(td.bad_speculation * 10 >= lost * 9, "{name}: {td:?}");
        assert!(td.frontend_bound * 100 <= lost, "{name}: {td:?}");
    }
}

/// One iterative divider per core, separate from the multiplier: a loop of
/// one independent divide and eight multiplies runs at the divider's issue
/// interval (18 cycles on ooo-medium, 10 on ooo-large's modern big-core
/// divider), not divide + multiplies back to back. The same holds for FP
/// division next to FP adds.
#[test]
fn dividers_do_not_block_multipliers() {
    let setup = "  li x5, 1000\n  li x6, 7";
    let muls: String = (0..8).map(|i| format!("  mul x{}, x5, x6\n", 10 + i)).collect();
    let fadds: String = (0..8).map(|i| format!("  fadd.d f{}, f1, f2\n", 10 + i)).collect();
    for (name, int_ii, fp_ii) in [("ooo-medium", 18.0, 12.0), ("ooo-large", 10.0, 4.0), ("inorder-dual", 18.0, 12.0)] {
        let per_iter = |body: &str| {
            let c = |n| run(perfect(name), &looped(body, n, setup)).cycles as f64;
            (c(600) - c(200)) / 400.0
        };
        let d = per_iter(&format!("  div x7, x5, x6\n{muls}"));
        assert!((d - int_ii).abs() < 0.05, "{name}: divide + 8 multiplies take {d} cycles per iteration");
        let f = per_iter(&format!("  fdiv.d f7, f1, f2\n{fadds}"));
        assert!((f - fp_ii).abs() < 0.05, "{name}: FP divide + 8 adds take {f} cycles per iteration");
    }
}

/// COARSE multithreading: a thread that never stalls kept the core until it
/// finished. With a switch quantum the threads share it, and each switch
/// costs `switch_penalty` issue cycles.
#[test]
fn coarse_threads_share_the_core_with_a_quantum() {
    let body: String = (0..8).map(|i| format!("  addi x{}, x{}, 1\n", 5 + i, 5 + i)).collect();
    let src = looped(&body, 20_000, "");
    let insts = |quantum: u32, penalty: u32| {
        let mut cfg = perfect("inorder-dual");
        cfg.inorder.threads = 2;
        cfg.inorder.thread_policy = ThreadPolicy::Coarse;
        cfg.inorder.switch_quantum = quantum;
        cfg.inorder.switch_penalty = penalty;
        cfg.sim.max_cycles = 20_000;
        let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.clone()), &[]).unwrap();
        let st = sim.run().unwrap();
        st.cores[0].threads.iter().map(|t| t.insts as f64).collect::<Vec<_>>()
    };
    let hog = insts(0, 0);
    assert!(hog[1] < 0.01 * hog[0], "without a quantum thread 0 monopolises the core: {hog:?}");
    let fair = insts(200, 0);
    assert!((fair[0] - fair[1]).abs() < 0.02 * fair[0], "quantum 200 shares the core: {fair:?}");
    // About one switch per 200 cycles, 3 cycles each: ~1.5% fewer instructions.
    let paid = insts(200, 3);
    let loss = 1.0 - (paid[0] + paid[1]) / (fair[0] + fair[1]);
    assert!(loss > 0.01 && loss < 0.02, "switch penalty costs {loss}");
}

/// x86 macro-fusion: `dec ecx; jnz` renames and retires as one micro-op.
/// A rename-bound loop of 12 `inc` + `dec` + `jnz` (14 micro-ops) on a
/// 4-wide renamer takes 13 / 4 cycles per iteration with fusion and 14 / 4
/// without (2000 iterations).
#[test]
fn x86_macro_fusion_saves_a_rename_slot() {
    let per_iter = |fusion: bool| {
        let mut cfg = preset("ooo-large").unwrap();
        cfg.mem.perfect = true;
        cfg.ooo.rename_width = 4;
        cfg.ooo.fus[0].count = 8;
        cfg.ooo.macro_fusion = fusion;
        let st = run_x86(cfg, X86_INC);
        (st.cycles as f64, st.cores[0].uops)
    };
    let (on, uops_on) = per_iter(true);
    let (off, uops_off) = per_iter(false);
    assert_eq!(uops_on, uops_off, "fusion changes slots, not micro-ops");
    assert!((on / 2000.0 - 3.25).abs() < 0.05, "fused: {} cycles per iteration", on / 2000.0);
    assert!((off / 2000.0 - 3.5).abs() < 0.05, "unfused: {} cycles per iteration", off / 2000.0);
}

/// Top-down `retiring` counts rename slots, and a fused branch uses none:
/// in a run stopped at `max_cycles` (micro-ops still in flight) it equals
/// the committed micro-ops minus the committed fused branches. Fused
/// branches were counted as slots when removing the in-flight micro-ops,
/// so nothing was removed and the in-flight slots stayed `retiring`.
#[test]
fn x86_fused_branches_retire_no_topdown_slot() {
    // Rename-bound, as in `x86_macro_fusion_saves_a_rename_slot`, so every
    // `jnz` is in the fetch buffer when its `dec` renames and fuses with it.
    let mut cfg = preset("ooo-large").unwrap();
    cfg.mem.perfect = true;
    cfg.ooo.rename_width = 4;
    cfg.ooo.fus[0].count = 8;
    cfg.sim.max_cycles = 3001;
    let st = run_x86(cfg, X86_INC);
    let c = &st.cores[0];
    assert_eq!(st.stop_reason, "max_cycles reached");
    assert!(c.avg_rob_occupancy > 4.0, "micro-ops in flight: {}", c.avg_rob_occupancy);
    let fused = c.op_mix["branch"];
    assert_eq!(c.topdown.retiring, c.uops - fused, "{:?}", c.topdown);
    let td = &c.topdown;
    let sum = td.retiring + td.bad_speculation + td.frontend_bound + td.backend_memory + td.backend_core;
    assert_eq!(sum, td.slots);
}

// ---------------------------------------------------------------------------
// DRAM timings follow the core clock; DRAM technology presets.
// ---------------------------------------------------------------------------

/// A chain of dependent loads 4160 bytes apart (each address adds the
/// value loaded, zero, to the previous one) without prefetchers: every
/// load misses all caches and nothing is written. Its DRAM read latency
/// stays the same in nanoseconds as the core clock rises from 1.5 to 6 GHz,
/// so the cycles grow and the run time falls far less than the clock rises
/// (the memory wall). With `clock_ghz = 0` (timings in core cycles, the
/// behaviour before DRAM timings had a clock) the cycles do not change.
#[test]
fn dram_bound_time_stays_constant_as_the_core_clock_rises() {
    let src =
        &looped("  ld t0, 0(a0)\n  add a0, a0, t0\n  add a0, a0, s1\n", 20_000, "  li a0, 0x40000000\n  li s1, 4160");
    let at = |ghz: f64, dram_clock: f64| {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.freq_ghz = ghz;
        cfg.mem.dram.clock_ghz = dram_clock;
        cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
        cfg.mem.l2.as_mut().unwrap().prefetcher = simpipe_core::mem::Prefetcher::None;
        run(cfg, src)
    };
    let clocks = [1.5, 3.0, 6.0];
    let st: Vec<SimStats> = clocks.iter().map(|&g| at(g, 3.0)).collect();
    let lat_ns: Vec<f64> =
        st.iter().zip(clocks).map(|(s, g)| s.dram.total_latency as f64 / s.dram.reads.max(1) as f64 / g).collect();
    for (l, g) in lat_ns.iter().zip(clocks) {
        assert!(
            (l / lat_ns[1] - 1.0).abs() < 0.03,
            "DRAM latency {l:.1} ns at {g} GHz vs {:.1} ns at 3 GHz",
            lat_ns[1]
        );
    }
    assert!(lat_ns[1] > 35.0 && lat_ns[1] < 60.0, "DRAM latency {:.1} ns", lat_ns[1]);
    let cyc: Vec<f64> = st.iter().map(|s| s.cycles as f64).collect();
    assert!(cyc[1] > 1.3 * cyc[0] && cyc[2] > 1.4 * cyc[1], "cycles {cyc:?}");
    let speedup = st[1].sim_seconds / st[2].sim_seconds;
    assert!(speedup > 1.0 && speedup < 1.4, "doubling the clock sped the walk up {speedup:.2}x");
    // Timings in core cycles: the cycles do not depend on the clock, and at
    // the reference clock both conventions agree exactly.
    let legacy: Vec<u64> = clocks.iter().map(|&g| at(g, 0.0).cycles).collect();
    assert!(legacy.iter().all(|&c| c == legacy[0]), "{legacy:?}");
    assert_eq!(legacy[1], st[1].cycles);
}

/// Every DRAM preset's idle row miss costs its controller overhead, tRCD,
/// tCAS and one 64-byte transfer, each converted from nanoseconds (nCK at
/// the preset's clock) to core cycles and rounded up, at any core clock.
#[test]
fn dram_presets_idle_row_miss_is_their_ns_at_the_core_clock() {
    use simpipe_core::mem::{Dram, DramConfig, DRAM_PRESETS};
    for &(name, _) in DRAM_PRESETS.iter().filter(|p| p.0 != "custom") {
        let p = DramConfig { t_refi: 0, ..DramConfig::preset_named(name).unwrap() };
        for ghz in [2.0, 3.0, 4.5] {
            let r = ghz / p.clock_ghz;
            let cyc = |n: u32| (n as f64 * r - 1e-9).ceil() as u64;
            // The bus counts sixteenths of a byte per core cycle.
            let burst = (64.0 * 16.0 / (p.bytes_per_cycle / r * 16.0).round()).ceil() as u64;
            let expect = cyc(p.overhead) / 2 * 2 + cyc(p.t_rcd) + cyc(p.t_cas) + burst;
            let got = Dram::new(p.at_clock(ghz)).access(0, 64, false, 0);
            assert_eq!(got, expect, "{name} at {ghz} GHz");
            let ns = (p.overhead + p.t_rcd + p.t_cas) as f64 / p.clock_ghz + 64.0 / (p.bytes_per_cycle * p.clock_ghz);
            assert!((got as f64 / ghz - ns).abs() < 4.0 / ghz, "{name} at {ghz} GHz: {got} cycles vs {ns:.2} ns");
        }
    }
    // DDR4-3200 behind a 3 GHz core: 16 + 22 + 22 nCK of 0.625 ns and a
    // 4-clock burst: 30 + 42 + 42 + 8 core cycles.
    let ddr4 = DramConfig { t_refi: 0, ..DramConfig::preset_named("ddr4-3200").unwrap() };
    assert_eq!(Dram::new(ddr4.at_clock(3.0)).access(0, 64, false, 0), 122);
}

/// A bandwidth-bound stream (a wide core with deep prefetching and many
/// MSHRs) runs faster on DRAM with more bandwidth; selecting a preset by key
/// works for the CPU, and the GPU's DRAM follows its clock.
#[test]
fn dram_presets_and_gpu_clock_change_memory_bound_runs() {
    let body = "  ld a1, 0(a0)\n  add a2, a2, a1\n  addi a0, a0, 64\n";
    let src = looped(body, 20_000, "  li a0, 0x40000000");
    let run_with = |dram: &str| {
        let mut cfg = preset("ooo-large").unwrap();
        for (k, v) in [
            ("mem.dram.preset", dram),
            ("mem.l1d.mshrs", "64"),
            ("mem.l2.mshrs", "64"),
            ("mem.l3.mshrs", "128"),
            ("mem.l1d.prefetcher", r#"{"kind":"stride","degree":8,"table":64}"#),
            ("mem.l2.prefetcher", r#"{"kind":"next_line","degree":4}"#),
        ] {
            cfg.set(k, v).unwrap();
        }
        run(cfg, &src)
    };
    let cycles: Vec<u64> = ["ddr4-3200", "ddr5-4800", "ddr5-6400"].iter().map(|p| run_with(p).cycles).collect();
    // 1.28 MB at 25.6, 38.4 and 51.2 GB/s (8.5, 12.8 and 17.1 bytes per
    // cycle at 3 GHz): each step at least 15% faster.
    assert!(
        cycles.windows(2).all(|w| (w[1] as f64) < 0.85 * w[0] as f64),
        "DDR4-3200, DDR5-4800, DDR5-6400: {cycles:?}"
    );
    assert!(cycles[0] as f64 > 20_000.0 * 64.0 / (25.6 / 3.0), "faster than DDR4-3200's peak: {cycles:?}");

    use simpipe_core::gpu::Gpu;
    let k = Gpu::assemble(
        "
.kernel copy
    ld.arg r0, [0]
    ld.arg r1, [1]
    mov r4, %wgid.x
    mov r5, %wgsize.x
    mov r6, %lid.x
    mad.u32 r7, r4, r5, r6
    shl r8, r7, 2
    add r9, r0, r8
    add r11, r1, r8
    ld.global.u32 r12, [r9]
    st.global.u32 [r11], r12
    exit
",
    )
    .unwrap();
    let cycles = |clock: f64| {
        let mut cfg = simpipe_core::gpu::preset("edu-small").unwrap();
        cfg.clock_ghz = clock;
        let mut g = Gpu::new(cfg).unwrap();
        let n = 262_144u64;
        let (a, b) = (g.alloc(4 * n), g.alloc(4 * n));
        g.launch(&k, [(n / 256) as u32, 1, 1], [256, 1, 1], &[a as u32, b as u32]).unwrap().cycles as f64
    };
    let (base, fast) = (cycles(1.4), cycles(2.8));
    assert!(fast > 1.6 * base && fast < 2.1 * base, "GPU at 2.8 GHz {fast} vs 1.4 GHz {base} cycles");
}

#[test]
fn legacy_gem5_trace_runs_on_every_preset() {
    // Trace rows carry no addresses: every core model treats their loads and
    // stores as L1 hits that no store orders.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/legacy/traces/histtab_tid_0_ctr_0.csv");
    for (name, _) in simpipe_core::config::PRESETS {
        let cfg = preset(name).unwrap();
        let mut sim = Simulation::from_trace_path(cfg, path, 0).unwrap();
        let st = sim.run().unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(st.insts > 0 && st.ipc > 0.0, "{name}");
        let loads: u64 = st.cores.iter().map(|c| c.loads).sum();
        assert!(loads > 0, "{name}: the trace has loads");
    }
}

#[test]
fn inorder_waits_on_write_after_write_hazards() {
    // `li a0` must not overwrite the result of the older load of a0 that is
    // still in flight: the consumer would issue at once with the load's
    // value lost. The writer waits for the load, so every iteration pays
    // the miss.
    let body = "  ld a0, 0(a1)\n  li a0, 5\n  add a2, a2, a0\n  add a1, a1, a3";
    let setup = "  li a1, 0x10000000\n  li a3, 4096\n";
    let per_iter = |body: &str| {
        let mut cfg = preset("inorder-scalar").unwrap();
        cfg.mem.l1d.prefetcher = simpipe_core::mem::Prefetcher::None;
        if let Some(l2) = cfg.mem.l2.as_mut() {
            l2.prefetcher = simpipe_core::mem::Prefetcher::None;
        }
        let a = run(cfg.clone(), &looped(body, 200, setup)).cycles;
        let b = run(cfg, &looped(body, 600, setup)).cycles;
        (b - a) as f64 / 400.0
    };
    let waw = per_iter(body);
    // The same loop with the load's result consumed: the miss latency.
    let raw = per_iter("  ld a0, 0(a1)\n  add a2, a2, a0\n  li a0, 5\n  add a1, a1, a3");
    assert!(waw > 30.0, "{waw}");
    assert!((waw - raw).abs() < 0.1 * raw, "waw {waw} raw {raw}");
}

#[test]
fn without_prediction_every_taken_branch_is_a_categorized_mispredict() {
    // An in-order core with prediction off flushes on every taken branch:
    // conditional branches (taken or not), calls and returns, indirect and
    // direct jumps. Each counts in its category; the branches in none of
    // them are the direct jumps and calls, all taken.
    let body =
        "  andi t0, t6, 1\n  beqz t0, 1f\n  addi a1, a1, 1\n1:\n  call f\n  la t1, 2f\n  jr t1\n  addi a1, a1, 7\n\
                2:\n  j 3f\n  addi a1, a1, 9\n3:\n";
    let src = format!("{}f:\n  addi a2, a2, 1\n  ret\n", looped(body, 400, ""));
    for (base, predict) in [("simpipe-mt", false), ("inorder-scalar", false), ("inorder-scalar", true)] {
        let mut cfg = preset(base).unwrap();
        cfg.inorder.branch_prediction = predict;
        let b = run(cfg, &src).cores[0].bpred.clone();
        let what = format!("{base}, prediction {predict}: {b:?}");
        assert!(b.returns >= 400 && b.indirect >= 800 && b.cond_branches >= 800, "{what}");
        let categorized = b.cond_mispredicts + b.return_mispredicts + b.indirect_mispredicts;
        if predict {
            assert_eq!(categorized, b.mispredicts, "{what}");
        } else {
            // The `j` (the call is `auipc` + `jalr`: an indirect call).
            let direct = b.branches - b.cond_branches - b.returns - b.indirect;
            assert!(direct >= 400, "{what}");
            assert_eq!(b.return_mispredicts, b.returns, "{what}");
            assert_eq!(b.indirect_mispredicts, b.indirect, "{what}");
            assert_eq!(categorized + direct, b.mispredicts, "{what}");
        }
    }
}
