//! Random valid configurations: a run never panics or hangs, commits exactly
//! the program's instructions with its exit code, keeps its top-down slots
//! consistent, and gives the same statistics with and without idle skipping.

use simpipe_core::bpred::{DirKind, IndirectKind, UpdateAt};
use simpipe_core::config::{preset, MemDepPolicy, SimConfig, ThreadPolicy, PRESETS};
use simpipe_core::isa::run_functional;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn example(rel: &str) -> String {
    let path = format!("{}/../../examples/{rel}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn example_bin(rel: &str) -> Vec<u8> {
    let path = format!("{}/../../examples/bin/{rel}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + self.next() % (hi - lo + 1)
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.next() as usize % xs.len()]
    }
}

/// AMOs, fences and stores racing loads to the same and to partially
/// overlapping addresses.
const ATOMICS: &str = r#"
.text
_start:
    addi sp, sp, -64
    li   t0, 1
    li   t6, 400
1:  amoadd.d t1, t0, (sp)
    sw   t6, 8(sp)
    ld   a2, 8(sp)
    sb   t6, 9(sp)
    lw   a3, 8(sp)
    fence rw, rw
    div  t2, t6, t0
    add  t3, sp, t2
    sd   t2, 16(sp)
    ld   a4, 16(sp)
    addi t6, t6, -1
    bnez t6, 1b
    li   a0, 7
    li   a7, 93
    ecall
"#;

/// x86: `dec ecx; jnz` loops around flag-setting arithmetic (macro-fusion),
/// a divide and a sqrtsd chain.
const X86_LOOP: &str = "31c0b9d0070000f20f51c04883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c3014883c301ffc975c831c0c3";

fn random_config(r: &mut Rng) -> SimConfig {
    let name = r.pick(PRESETS).0;
    let mut c = preset(name).unwrap();
    c.cores = r.pick(&[1, 1, 2, 3]);
    let o = &mut c.ooo;
    o.fetch_width = r.range(1, 8);
    o.fetch_block_bytes = r.pick(&[8, 16, 32, 64]);
    o.max_taken_per_cycle = r.range(1, 3);
    o.fetch_buffer = o.fetch_width + r.range(0, 24);
    o.frontend_latency = r.range(0, 12);
    o.rename_width = r.range(1, 8);
    o.issue_width = r.range(1, 10);
    o.commit_width = r.range(1, 8);
    o.rob_size = o.rename_width + r.range(0, 200);
    o.iq_size = r.range(1, 96);
    o.lq_size = r.range(1, 48);
    o.sq_size = r.range(1, 48);
    o.store_buffer = r.range(1, 16);
    o.store_drain_width = r.range(1, 4);
    o.int_phys_regs = r.range(33, 200);
    o.fp_phys_regs = r.range(33, 200);
    o.mispredict_penalty = r.range(0, 20);
    o.decode_redirect_penalty = r.range(0, 5);
    o.mem_dep = r.pick(&[MemDepPolicy::Conservative, MemDepPolicy::StoreSets, MemDepPolicy::Oracle]);
    o.store_forward_latency = r.range(0, 6);
    o.macro_fusion = r.coin();
    o.wrong_path = r.coin();
    let i = &mut c.inorder;
    i.threads = r.range(1, 4);
    i.fetch_width = r.range(1, 4);
    i.fetch_queue = i.fetch_width + r.range(0, 12);
    i.fetch_delay = r.range(0, 3);
    i.fetch_blocking = r.coin();
    i.issue_width = r.range(1, 3);
    i.execute_stages = r.range(1, 8);
    i.forwarding = r.coin();
    i.thread_policy = r.pick(&[ThreadPolicy::Rr, ThreadPolicy::Event, ThreadPolicy::Coarse, ThreadPolicy::Icount]);
    i.switch_quantum = r.pick(&[0, 1, 7, 50]);
    i.switch_penalty = r.range(0, 4);
    i.branch_prediction = r.coin();
    i.branch_resolve_stage = r.range(0, 5);
    i.mispredict_penalty = r.range(0, 6);
    i.store_buffer = r.range(1, 8);
    for fus in [&mut c.ooo.fus, &mut c.inorder.fus] {
        for p in fus.iter_mut() {
            p.count = r.range(1, 3);
            for op in p.ops.iter_mut() {
                op.latency = r.range(1, 20);
                op.pipelined = r.coin();
                op.interval = r.pick(&[0, 0, 1, 2, 5]);
            }
        }
    }
    let b = &mut c.bpred;
    b.kind = r.pick(&DirKind::all().collect::<Vec<_>>());
    b.indirect_kind = r.pick(&IndirectKind::all().collect::<Vec<_>>());
    b.update_at = r.pick(&[UpdateAt::Fetch, UpdateAt::Commit]);
    b.btb_assoc = r.pick(&[1, 2, 4]);
    b.btb_entries = b.btb_assoc * r.pick(&[1, 16, 512]);
    b.btb_l0_entries = r.pick(&[0, 1, 8, 64]);
    b.btb_bubble = r.range(0, 4);
    b.ras_entries = r.range(1, 32);
    b.table_bits = r.range(2, 14);
    b.history_bits = r.range(1, 20);
    b.tage_tables = r.range(1, 8);
    b.tage_table_bits = r.range(2, 11);
    b.tage_max_history = r.range(8, 300);
    b.tage_tag_bits = r.range(4, 16);
    b.tage_tag_spread = r.range(0, 8);
    b.perceptron_tables = r.range(1, 32);
    b.perceptron_table_bits = r.range(4, 12);
    b.perceptron_history = r.range(b.perceptron_tables, b.perceptron_tables * 16).min(256);
    b.loop_bits = r.range(1, 8);
    b.sc_tables = r.range(1, 8);
    b.sc_table_bits = r.range(4, 12);
    b.ittage_tables = r.range(1, 12);
    b.ittage_table_bits = r.range(4, 11);
    b.ittage_tag_bits = r.range(4, 16);
    b.ittage_max_history = r.range(8, 300);
    c.mem.perfect = r.coin() && r.coin();
    c.mem.l1d.hit_latency = r.range(1, 5);
    c.mem.l1d.mshrs = r.range(1, 8);
    c.sim.deadlock_cycles = 2_000_000;
    c
}

fn slots_consistent(st: &SimStats) -> bool {
    st.cores.iter().all(|c| {
        let t = &c.topdown;
        t.retiring + t.bad_speculation + t.frontend_bound + t.backend_memory + t.backend_core == t.slots
            && t.memory_l1 + t.memory_l2 + t.memory_l3 + t.memory_dram + t.memory_store == t.backend_memory
            && t.frontend_latency + t.frontend_bandwidth == t.frontend_bound
    })
}

fn strip(mut st: SimStats) -> SimStats {
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st
}

#[test]
fn random_configurations_keep_architectural_results_and_exact_idle_skipping() {
    // Dhrystone prints the simulated time it measured, so its output, and
    // the instructions printing it takes, follow the configuration: only its
    // exit code is architectural.
    let programs: Vec<(&str, Program, bool)> = vec![
        ("store_forward.s", Program::RiscvAsm(example("riscv/store_forward.s")), false),
        ("branchy.s", Program::RiscvAsm(example("riscv/branchy.s")), false),
        ("atomics", Program::RiscvAsm(ATOMICS.into()), false),
        ("x86 loop", Program::X86Code(hex(X86_LOOP)), false),
        ("x86 dhrystone", Program::Elf(example_bin("x86/dhrystone")), true),
    ];
    let mut r = Rng(0x5eed);
    for round in 0..24 {
        let cfg = random_config(&mut r);
        cfg.validate().unwrap_or_else(|e| panic!("round {round}: generated an invalid configuration: {e}"));
        for (name, prog, reads_clock) in &programs {
            let (mut fe, _) = prog.frontend(&[], &[], false).unwrap();
            let n = run_functional(fe.as_mut(), u64::MAX).unwrap();
            let exit = fe.exit_code();
            let what = format!("round {round} ({}) {name}", cfg.name);
            let st = Simulation::new(cfg.clone(), prog, &[]).unwrap().run().unwrap_or_else(|e| panic!("{what}: {e}"));
            for c in &st.cores {
                for t in &c.threads {
                    if *reads_clock {
                        assert_eq!(t.exit_code, exit, "{what}: thread {}", t.tid);
                    } else {
                        assert_eq!((t.insts, t.exit_code), (n, exit), "{what}: thread {}", t.tid);
                    }
                }
            }
            assert!(slots_consistent(&st), "{what}: top-down slots {:?}", st.cores[0].topdown);
            let mut sim = Simulation::new(cfg.clone(), prog, &[]).unwrap();
            sim.set_idle_skip(false);
            let exact = sim.run().unwrap();
            assert!(strip(exact) == strip(st), "{what}: idle skipping changed the statistics");
        }
    }
}
