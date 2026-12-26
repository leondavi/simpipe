//! Sleeps and timed waits of a multithreaded process: while every core is
//! idle until a timer, `run` jumps straight to it, so the host time of a
//! sleep does not grow with its simulated length, and the results equal
//! those of stepping through every cycle.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::sim::{Program, Simulation, MAX_CYCLES, RUN_STEP};
use simpipe_core::stats::SimStats;

/// A program that sleeps `secs` seconds (in `n` sleeps) and exits.
fn sleeper(secs: u64, nsecs: u64, n: u32) -> Program {
    Program::RiscvAsm(format!(
        "
    .data
ts: .dword {secs}, {nsecs}
    .text
_start:
    li   s0, {n}
1:  la   a0, ts
    li   a1, 0
    li   a7, 101
    ecall
    addi s0, s0, -1
    bnez s0, 1b
    li   a0, 7
    li   a7, 93
    ecall
"
    ))
}

fn mt(model: &str, cores: u32) -> SimConfig {
    let mut c = preset(model).unwrap();
    c.cores = cores;
    c.sim.multithreaded = true;
    c
}

fn sim(cfg: SimConfig, prog: &Program, args: &[&str]) -> Simulation {
    let argv: Vec<String> = std::iter::once("prog").chain(args.iter().copied()).map(String::from).collect();
    Simulation::new(cfg, prog, &argv).unwrap()
}

/// Everything but host time and speed.
fn timing(st: &SimStats) -> String {
    let mut st = st.clone();
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st.to_json()
}

/// A day of sleep: 2.6e14 cycles at 3 GHz, which `run` used to cross
/// 2^20 cycles per step (some 2.5e8 steps).
#[test]
fn a_long_sleep_costs_no_host_time() {
    let t0 = std::time::Instant::now();
    let st = sim(mt("ooo-small", 2), &sleeper(86_400, 0, 1), &[]).run().unwrap();
    assert_eq!((st.stop_reason.as_str(), st.exit_code), ("program exited", Some(7)));
    assert!(st.cycles >= 259_200_000_000_000, "{}", st.cycles);
    assert!(st.cycles < 259_200_001_000_000, "{}", st.cycles);
    assert!(t0.elapsed().as_secs() < 20, "{:?}", t0.elapsed());
}

/// A sleep beyond the last cycle a run reaches (`MAX_CYCLES`, 2^50) stops
/// the run there, with or without `sim.max_cycles`: about 95 years, and
/// the longest a timespec can ask for.
#[test]
fn a_sleep_past_the_cycle_limit_stops_at_it() {
    let limit = format!("cycle limit reached ({MAX_CYCLES} cycles)");
    for (secs, nsecs) in [(3_000_000_000, 0), (i64::MAX as u64, 999_999_999)] {
        for (model, cores) in [("ooo-small", 2), ("inorder-dual", 1)] {
            let st = sim(mt(model, cores), &sleeper(secs, nsecs, 1), &[]).run().unwrap();
            assert_eq!((st.stop_reason.as_str(), st.cycles, st.exit_code), (limit.as_str(), MAX_CYCLES, None));
            let mut cfg = mt(model, cores);
            cfg.sim.max_cycles = u64::MAX;
            let st = sim(cfg, &sleeper(secs, nsecs, 1), &[]).run().unwrap();
            assert_eq!((st.stop_reason.as_str(), st.cycles), (limit.as_str(), MAX_CYCLES));
        }
    }
}

/// A sleep that ends after `sim.max_cycles` stops the run at that cycle.
#[test]
fn a_sleep_past_max_cycles_stops_at_max_cycles() {
    for (model, cores) in [("ooo-small", 2), ("inorder-dual", 1)] {
        let mut cfg = mt(model, cores);
        cfg.sim.max_cycles = 5_000_000;
        let st = sim(cfg.clone(), &sleeper(10, 0, 1), &[]).run().unwrap();
        assert_eq!((st.stop_reason.as_str(), st.cycles, st.exit_code), ("max_cycles reached", 5_000_000, None));
        // The same at a cycle between two steps and right after one.
        for max in [3 * RUN_STEP + 17, 2 * RUN_STEP + 1] {
            cfg.sim.max_cycles = max;
            let st = sim(cfg.clone(), &sleeper(10, 0, 1), &[]).run().unwrap();
            assert_eq!((st.stop_reason.as_str(), st.cycles), ("max_cycles reached", max), "{model}");
        }
    }
}

/// Jumping over a sleep gives exactly the results of stepping through it:
/// `run` against steps of `RUN_STEP` and of 997 cycles, on sleeps longer
/// and shorter than a step and on timed waits of several threads.
#[test]
fn skipping_a_sleep_matches_stepping_through_it() {
    let pthreads =
        Program::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin/riscv/mt-pthreads")).unwrap();
    let cases: [(Program, &[&str], SimConfig); 4] = [
        (sleeper(0, 3_000_000, 3), &[], mt("ooo-small", 2)),
        (sleeper(0, 120_000, 5), &[], mt("inorder-dual", 1)),
        (pthreads.clone(), &[], mt("ooo-small", 4)),
        (pthreads, &[], {
            let mut c = mt("inorder-dual", 2);
            c.sim.sample_interval = 50_000;
            c
        }),
    ];
    for (prog, args, cfg) in cases {
        let st = sim(cfg.clone(), &prog, args).run().unwrap();
        assert_eq!(st.stop_reason, "program exited");
        for k in [RUN_STEP, 997] {
            let mut s = sim(cfg.clone(), &prog, args);
            while s.step(k).unwrap() {}
            assert_eq!(timing(&s.stats()), timing(&st), "{} cores, steps of {k}", cfg.cores);
        }
        // Steps of `run` of changing sizes (as a paced caller takes them).
        let mut s = sim(cfg.clone(), &prog, args);
        let mut k = 1u64;
        while s.run_step_for(k).unwrap() {
            k = (k * 7 + 3) % 200_003;
        }
        assert_eq!(timing(&s.stats()), timing(&st), "{} cores, run steps of changing sizes", cfg.cores);
    }
}
