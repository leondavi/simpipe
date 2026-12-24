//! The time programs read follows the simulated clock: cycle counters count
//! core cycles of the timing model, time counters and time system calls count
//! simulated nanoseconds (cycles / freq_ghz), instruction counters count
//! instructions, and functional runs keep 1 instruction = 1 cycle = 1 ns.

use simpipe_core::config::preset;
use simpipe_core::isa::run_functional;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

/// Reads cycle, time and instret before and after a loop of dependent
/// multiplies (s0/s1 cycle, s2/s3 time, s4/s5 instret). The leading `nop`
/// takes the first fetch's instruction-cache miss: an instruction reads the
/// clock when the fetch stage first asks for it, before a miss on it is
/// served, so a read in the very first instruction would see cycle 0 while
/// the next one sees the cycle the line arrived.
const MUL_LOOP: &str = "
    nop
    rdcycle s0
    rdtime s2
    rdinstret s4
    li t0, 20000
    li t1, 3
loop:
    mul t1, t1, t0
    addi t0, t0, -1
    bnez t0, loop
    rdcycle s1
    rdtime s3
    rdinstret s5
    li a0, 0
    ebreak
";

/// As `MUL_LOOP`, with loads 4 KiB apart over 2 MiB of the stack: every load
/// misses the caches, so the core sits idle waiting for DRAM.
const LOAD_LOOP: &str = "
    nop
    rdcycle s0
    rdtime s2
    rdinstret s4
    li t0, 512
    mv t2, sp
    li t3, 4096
loop:
    sub t2, t2, t3
    ld t1, 0(t2)
    addi t0, t0, -1
    bnez t0, loop
    rdcycle s1
    rdtime s3
    rdinstret s5
    li a0, 0
    ebreak
";

/// The counters read by the program: (cycle, time, instret) deltas.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct Deltas {
    cycles: u64,
    ns: u64,
    insts: u64,
}

fn reg(sim: &mut Simulation, name: &str) -> u64 {
    sim.regs(0, 0).into_iter().find(|r| r.name == name).unwrap_or_else(|| panic!("no register {name}")).value
}

fn deltas(sim: &mut Simulation) -> Deltas {
    Deltas {
        cycles: reg(sim, "s1") - reg(sim, "s0"),
        ns: reg(sim, "s3") - reg(sim, "s2"),
        insts: reg(sim, "s5") - reg(sim, "s4"),
    }
}

fn run_asm(src: &str, preset_name: &str, edit: impl FnOnce(&mut Simulation)) -> (Deltas, SimStats) {
    let cfg = preset(preset_name).unwrap();
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap();
    edit(&mut sim);
    let st = sim.run().unwrap();
    (deltas(&mut sim), st)
}

fn run_cfg(src: &str, cfg: simpipe_core::config::SimConfig) -> (Deltas, SimStats) {
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).unwrap();
    let st = sim.run().unwrap();
    (deltas(&mut sim), st)
}

#[test]
fn functional_runs_count_one_cycle_and_one_ns_per_instruction() {
    let (mut fe, _) = Program::RiscvAsm(MUL_LOOP.into()).frontend(&[], &[], false).unwrap();
    run_functional(fe.as_mut(), u64::MAX).unwrap();
    let get = |n: &str| fe.regs().into_iter().find(|r| r.name == n).unwrap().value;
    // The two reads of each counter are the same number of instructions
    // apart (the loop and its set-up).
    let insts = get("s5") - get("s4");
    assert!(insts > 3 * 20000, "{insts}");
    assert_eq!(get("s1") - get("s0"), insts);
    assert_eq!(get("s3") - get("s2"), insts);
}

#[test]
fn cycle_counters_follow_the_timing_model() {
    let (small, st_small) = run_asm(MUL_LOOP, "inorder-scalar", |_| {});
    let (large, st_large) = run_asm(MUL_LOOP, "ooo-large", |_| {});
    // Instruction counts do not depend on the micro-architecture.
    assert_eq!(small.insts, large.insts);
    for (d, st) in [(small, &st_small), (large, &st_large)] {
        // The loop is almost the whole program: the cycles read by the
        // program cover all but the pipeline fill (a cold instruction miss)
        // and the drain after the last read.
        assert!(d.cycles <= st.cycles, "{d:?} vs {} cycles", st.cycles);
        assert!(d.cycles + 1000 >= st.cycles, "{d:?} vs {} cycles", st.cycles);
        // time = cycles / 3 GHz (integer nanoseconds).
        assert!((d.ns as i64 - (d.cycles / 3) as i64).abs() <= 1, "{d:?}");
    }
    // A dependent 3-cycle multiply per iteration bounds both cores alike;
    // the scalar in-order core also pays for the loop overhead.
    assert!(small.cycles > large.cycles, "{small:?} vs {large:?}");
}

#[test]
fn time_counts_simulated_nanoseconds_at_the_core_frequency() {
    for ghz in [1.0, 2.0, 4.0] {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.freq_ghz = ghz;
        let (d, _) = run_cfg(LOAD_LOOP, cfg);
        let want = (d.cycles as f64 / ghz) as i64;
        assert!((d.ns as i64 - want).abs() <= 1, "{ghz} GHz: {d:?}");
    }
}

#[test]
fn counters_are_identical_with_and_without_idle_skipping() {
    for p in ["inorder-scalar", "ooo-medium", "simpipe-mt"] {
        let (skip, a) = run_asm(LOAD_LOOP, p, |_| {});
        let (tick, b) = run_asm(LOAD_LOOP, p, |s| s.set_idle_skip(false));
        assert_eq!(skip, tick, "{p}");
        assert_eq!(a.cycles, b.cycles, "{p}");
    }
}

#[test]
fn untimed_phases_count_one_cycle_per_instruction_and_time_never_goes_back() {
    let mut cfg = preset("ooo-medium").unwrap();
    // The first four instructions (nop and the reads before the loop) run
    // before the timing model starts, then 1000 more are warmed up.
    cfg.sim.fast_forward_insts = 4;
    cfg.sim.warmup_insts = 1000;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(MUL_LOOP.into()), &[]).unwrap();
    sim.run().unwrap();
    // rdcycle at instruction 1, rdtime at 2 (2 cycles: 0 ns at 3 GHz),
    // rdinstret at 3, all untimed.
    assert_eq!((reg(&mut sim, "s0"), reg(&mut sim, "s2"), reg(&mut sim, "s4")), (1, 0, 3));
    let d = deltas(&mut sim);
    // At least the warmed-up instructions counted one cycle each.
    assert!(d.cycles > 1000, "{d:?}");
    assert!(d.ns >= d.cycles / 3, "{d:?}");
}

/// The number after `label` in `out`.
fn field(out: &str, label: &str) -> f64 {
    let line = out.lines().find(|l| l.starts_with(label)).unwrap_or_else(|| panic!("no `{label}` in\n{out}"));
    line[label.len()..].trim().trim_start_matches(':').trim().parse().unwrap()
}

fn run_example(rel: &str, preset_name: &str) -> (String, SimStats) {
    let path = format!("{}/../../examples/bin/{rel}", env!("CARGO_MANIFEST_DIR"));
    let prog = Program::from_file(&path).unwrap();
    let mut sim = Simulation::new(preset(preset_name).unwrap(), &prog, &["bench".to_string()]).unwrap();
    let st = sim.run().unwrap();
    (sim.output(), st)
}

/// CoreMark times its run with clock_gettime(CLOCK_REALTIME) in microsecond
/// ticks, so its time and score follow the simulated cycles.
#[test]
fn coremark_reports_the_simulated_time_of_each_configuration() {
    for isa in ["riscv", "x86"] {
        let mut scores = vec![];
        for p in ["inorder-scalar", "ooo-large"] {
            let (out, st) = run_example(&format!("{isa}/coremark"), p);
            let us = field(&out, "Total ticks");
            // The timed part is most of the run: the microseconds it reports
            // are within 10% below the whole run's cycles at 3 GHz.
            let whole_us = st.cycles as f64 / 3000.0;
            assert!(us <= whole_us && us >= 0.9 * whole_us, "{isa} {p}: {us} us, run {whole_us} us");
            scores.push((field(&out, "Iterations/Sec"), st.cycles));
        }
        // Scores are inversely proportional to the cycles (within 10%).
        let (s0, c0) = scores[0];
        let (s1, c1) = scores[1];
        let ratio = (s1 / s0) / (c0 as f64 / c1 as f64);
        assert!((0.9..1.1).contains(&ratio), "{isa}: scores {s0} {s1}, cycles {c0} {c1}");
        assert!(s1 > 2.0 * s0, "{isa}: {s0} vs {s1}");
    }
}

/// Dhrystone (both ISAs) times its main loop with clock_gettime in
/// nanoseconds and reports microseconds per run, Dhrystones per second and
/// DMIPS of the simulated machine, consistent with its cycles at freq_ghz.
#[test]
fn dhrystone_reports_the_simulated_time_of_each_configuration() {
    const US: &str = "Microseconds for one run through Dhrystone";
    for isa in ["riscv", "x86"] {
        let path = format!("{}/../../examples/bin/{isa}/dhrystone", env!("CARGO_MANIFEST_DIR"));
        // Functional: 1 instruction = 1 ns, so this is instructions per run.
        let (mut fe, _) = Program::from_file(&path).unwrap().frontend(&["bench".into()], &[], false).unwrap();
        run_functional(fe.as_mut(), u64::MAX).unwrap();
        let insts_per_run = field(&String::from_utf8_lossy(fe.output()), US) * 1000.0;
        let mut cycles_per_run = vec![];
        for p in ["inorder-scalar", "ooo-large"] {
            let (out, st) = run_example(&format!("{isa}/dhrystone"), p);
            let us = field(&out, US);
            let dps = field(&out, "Dhrystones per Second");
            let dmips = field(&out, "DMIPS");
            // The three figures agree with each other.
            assert!((us * dps / 1e6 - 1.0).abs() < 0.01, "{isa} {p}: {us} us, {dps}/s");
            assert!((dps / 1757.0 - dmips).abs() < 0.011, "{isa} {p}: {dps}/s, {dmips} DMIPS");
            // Cycles per run at 3 GHz: the main loop's CPI is at most the
            // whole run's (which adds start-up and printing) and not far
            // below it.
            let c = us * 3000.0;
            let loop_cpi = c / insts_per_run;
            let cpi = st.cycles as f64 / st.insts as f64;
            assert!(loop_cpi <= cpi * 1.02 && loop_cpi >= 0.6 * cpi, "{isa} {p}: loop CPI {loop_cpi}, run CPI {cpi}");
            cycles_per_run.push(c);
        }
        assert!(cycles_per_run[0] > 3.0 * cycles_per_run[1], "{isa}: {cycles_per_run:?}");
    }
}

/// rdtsc counts core cycles.
#[test]
fn x86_rdtsc_counts_core_cycles() {
    // Two rdtsc reads around a 5000-iteration loop; the delta ends up in rbx.
    let code: Vec<u8> = [
        &[0x0f, 0x31][..],         // rdtsc
        &[0x49, 0x89, 0xc0],       // mov r8, rax
        &[0x49, 0x89, 0xd1],       // mov r9, rdx
        &[0xb9, 0x88, 0x13, 0, 0], // mov ecx, 5000
        &[0x48, 0x0f, 0xaf, 0xdb], // imul rbx, rbx
        &[0xff, 0xc9],             // dec ecx
        &[0x75, 0xf8],             // jnz -8
        &[0x0f, 0x31],             // rdtsc
        &[0x48, 0xc1, 0xe2, 0x20], // shl rdx, 32
        &[0x48, 0x09, 0xd0],       // or rax, rdx
        &[0x49, 0xc1, 0xe1, 0x20], // shl r9, 32
        &[0x4d, 0x09, 0xc8],       // or r8, r9
        &[0x4c, 0x29, 0xc0],       // sub rax, r8
        &[0x48, 0x89, 0xc3],       // mov rbx, rax
        &[0x31, 0xc0],             // xor eax, eax
        &[0xc3],                   // ret
    ]
    .concat();
    let delta = |p: &str| {
        let mut sim = Simulation::new(preset(p).unwrap(), &Program::X86Code(code.clone()), &[]).unwrap();
        let st = sim.run().unwrap();
        let rbx = sim.regs(0, 0).into_iter().find(|r| r.name == "rbx").unwrap().value;
        (rbx, st.cycles)
    };
    let (small, c_small) = delta("inorder-scalar");
    let (large, c_large) = delta("ooo-large");
    for (d, c) in [(small, c_small), (large, c_large)] {
        assert!(d <= c && d + 1000 >= c, "rdtsc delta {d}, run {c} cycles");
    }
    assert!(small > large, "{small} vs {large}");
    // Functional: one cycle per instruction (5000 * 3 + 4 between the reads).
    let (mut fe, _) = Program::X86Code(code.clone()).frontend(&[], &[], false).unwrap();
    run_functional(fe.as_mut(), u64::MAX).unwrap();
    let rbx = fe.regs().into_iter().find(|r| r.name == "rbx").unwrap().value;
    assert_eq!(rbx, 5000 * 3 + 4);
}

/// `elapsed` and the check printed by tests/data/mt_clock.c.
fn mt_clock_result(out: &str) -> (bool, u64, u64) {
    let w: Vec<&str> = out.split_whitespace().collect();
    assert_eq!((w.len(), w[0], w[2], w[4]), (6, "clock", "file", "elapsed"), "{out}");
    (w[1] == "ok", w[3].parse().unwrap(), w[5].parse().unwrap())
}

/// The threads of a multithreaded process read one clock: the global cycle
/// at the fetch of each reading, so every thread's readings lie between the
/// main thread's before and after, never go backwards, and the elapsed time
/// matches the simulated cycles. They also share one file system (one
/// descriptor, one offset). Checkpoints refuse a multithreaded process.
#[test]
fn threads_of_a_process_read_one_clock_and_share_files() {
    let path = format!("{}/tests/data/mt_clock.riscv64", env!("CARGO_MANIFEST_DIR"));
    let prog = Program::from_file(&path).unwrap();
    let run = |cores: u32, skip: bool| {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.cores = cores;
        cfg.sim.multithreaded = true;
        let mut sim = Simulation::new(cfg, &prog, &["mt_clock".to_string()]).unwrap();
        sim.set_idle_skip(skip);
        let st = sim.run().unwrap();
        (st, sim.output(), sim.written_files())
    };
    for cores in [1, 2, 4] {
        let (st, out, files) = run(cores, true);
        let (ok, size, elapsed) = mt_clock_result(&out);
        assert!(ok, "{cores} cores: {out}");
        assert_eq!(size, 4 * "thread 0\n".len() as u64, "{cores} cores");
        assert_eq!(files.len(), 1, "{cores} cores: one shared file system");
        assert_eq!(files[0].0, "/log.txt");
        // Most of the run is between the two readings (3 GHz).
        let cycles = st.cycles as f64;
        assert!((elapsed as f64) * 3.0 <= cycles && (elapsed as f64) * 3.0 >= 0.5 * cycles, "{elapsed} ns, {cycles}");
        // Deterministic, with or without idle skipping.
        let (st2, out2, _) = run(cores, false);
        assert_eq!((out2, st2.cycles), (out, st.cycles), "{cores} cores");
    }
    // Functional: one clock counting the instructions of all threads.
    let (fe, _) = prog.frontend(&["mt_clock".to_string()], &[], false).unwrap();
    let (n, p) = simpipe_core::threads::run_functional(fe, u64::MAX, 1000).unwrap();
    let out = String::from_utf8_lossy(simpipe_core::threads::locked(&p).output()).into_owned();
    let (ok, _, elapsed) = mt_clock_result(&out);
    assert!(ok && elapsed < n, "{out} after {n} instructions");
    // A multithreaded process cannot be checkpointed.
    let mut cfg = preset("ooo-small").unwrap();
    cfg.sim.multithreaded = true;
    let p = simpipe_core::threads::process_for(&cfg, std::slice::from_ref(&prog), &[], &Default::default()).unwrap().0;
    let ctx = simpipe_core::threads::Process::context(&p, 0);
    let e = simpipe_core::checkpoint::Checkpoint::capture(
        ctx.as_ref(),
        &Default::default(),
        prog.meta(),
        &[],
        simpipe_core::checkpoint::CkptAt::Insts(0),
    )
    .unwrap_err();
    assert!(e.to_string().contains("multithreaded process"), "{e}");
}
