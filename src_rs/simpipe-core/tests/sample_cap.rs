//! `sim.max_samples`: the time series stays bounded on long runs. When it
//! reaches the cap, adjacent samples merge in pairs and the interval doubles,
//! so the series equals the one a run with the coarser interval records.

use simpipe_core::config::{self, SimConfig};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::Sample;

/// Strided loads and stores over 64 KiB (L1D misses) and a data-dependent
/// branch (mispredictions), so every sampled rate varies over time.
const PROGRAM: &str = "
.data
arr: .space 65536
.text
_start:
  li s0, 0
  li s1, 40000
  la s2, arr
  li t3, 2654435761
  li s3, 0
1:
  andi t0, s0, 1023
  slli t0, t0, 6
  add t1, s2, t0
  ld t2, 0(t1)
  addi t2, t2, 1
  sd t2, 0(t1)
  mul t4, s0, t3
  srli t4, t4, 13
  andi t4, t4, 1
  beqz t4, 2f
  addi s3, s3, 1
2:
  addi s0, s0, 1
  blt s0, s1, 1b
  li a7, 93
  li a0, 0
  ecall
";

fn cfg(interval: u64, cap: u64) -> SimConfig {
    let mut c = config::preset("ooo-small").unwrap();
    c.sim.sample_interval = interval;
    c.sim.max_samples = cap;
    c
}

/// Run to the end in steps of `step` cycles: (samples, final interval, cycles).
fn run(c: SimConfig, step: u64) -> (Vec<Sample>, u64, u64) {
    let mut sim = Simulation::new(c, &Program::RiscvAsm(PROGRAM.into()), &["cap".to_string()]).unwrap();
    while sim.step(step).unwrap() {}
    let st = sim.stats();
    assert_eq!(st.exit_code, Some(0));
    (st.samples, sim.sample_interval(), st.cycles)
}

#[test]
fn a_capped_series_equals_the_series_at_the_coarser_interval() {
    let (capped, every, cycles) = run(cfg(50, 16), 1 << 20);
    assert!(capped.len() <= 16, "{} samples", capped.len());
    assert!(capped.len() >= 8, "a merge halves a full series: {} samples", capped.len());
    // The interval doubled once per merge.
    assert!(every > 50 && (every / 50).is_power_of_two(), "interval {every}");
    // Exactly what a run at the final interval records, every field equal.
    let (coarse, every2, _) = run(cfg(every, 0), 1 << 20);
    assert_eq!(every2, every);
    assert_eq!(capped, coarse);
    // The series covers the whole run.
    let last = capped.last().unwrap().cycle;
    assert!(cycles - last < every, "last sample at {last} of {cycles} cycles");
    assert!(capped.windows(2).all(|w| w[1].cycle - w[0].cycle == every));
}

#[test]
fn the_cap_bounds_an_interval_of_one_cycle() {
    let (s, every, cycles) = run(cfg(1, 64), 1 << 20);
    assert!(s.len() <= 64 && s.len() >= 32, "{} samples over {cycles} cycles", s.len());
    assert!(cycles - s.last().unwrap().cycle < every);
    // No limit: one sample per cycle.
    let (all, every0, cycles0) = run(cfg(1, 0), 1 << 20);
    assert_eq!(every0, 1);
    assert_eq!(cycles0, cycles);
    assert!(all.len() as u64 >= cycles - 1, "{} samples over {cycles} cycles", all.len());
    // The capped series is a subset of the full one's boundaries, with the
    // rates of the merged windows.
    let at = |c: u64| all.iter().find(|x| x.cycle == c).unwrap();
    for w in s.windows(2) {
        let (a, b) = (at(w[0].cycle), at(w[1].cycle));
        assert_eq!(b.insts, w[1].insts);
        let ipc = (b.insts - a.insts) as f64 / (b.cycle - a.cycle) as f64;
        assert!((w[1].ipc - ipc).abs() < 1e-12, "{} vs {ipc}", w[1].ipc);
    }
}

#[test]
fn coarsening_does_not_depend_on_the_step_size() {
    let whole = run(cfg(20, 10), 1 << 20);
    for step in [1, 7, 333, 5000] {
        assert_eq!(run(cfg(20, 10), step), whole, "steps of {step} cycles");
    }
}

#[test]
fn an_odd_cap_keeps_at_most_that_many_samples() {
    let (s, every, cycles) = run(cfg(40, 9), 1 << 20);
    assert!(s.len() <= 9, "{} samples", s.len());
    assert!(cycles - s.last().unwrap().cycle < every);
    assert!(s.windows(2).all(|w| w[1].cycle > w[0].cycle && w[1].insts >= w[0].insts));
}

/// An odd cap merges like the even number below it: the samples stay
/// evenly spaced (a merge of an odd count used to leave the last sample
/// on its own, half as wide as the others, and shift every boundary
/// after it), and equal those of a run at the final interval.
#[test]
fn an_odd_cap_keeps_the_series_regular() {
    for (odd, even) in [(9, 8), (17, 16), (3, 2)] {
        let (s, every, _) = run(cfg(40, odd), 1 << 20);
        assert_eq!(run(cfg(40, even), 1 << 20), run(cfg(40, odd), 1 << 20), "cap {odd}");
        assert!(s.windows(2).all(|w| w[1].cycle - w[0].cycle == every), "cap {odd}: {s:?}");
        assert_eq!(s[0].cycle, every, "cap {odd}");
        let (coarse, _, _) = run(cfg(every, 0), 1 << 20);
        assert_eq!(s, coarse, "cap {odd}");
    }
}

#[test]
fn the_default_cap_and_validation() {
    let c = SimConfig::default();
    assert_eq!(c.sim.max_samples, config::DEFAULT_MAX_SAMPLES);
    // A configuration saved before the key existed loads with the default.
    let mut v = serde_json::to_value(&c).unwrap();
    v["sim"].as_object_mut().unwrap().remove("max_samples");
    let back: SimConfig = serde_json::from_value(v).unwrap();
    assert_eq!(back.sim.max_samples, config::DEFAULT_MAX_SAMPLES);
    let mut bad = cfg(10, 1);
    assert!(bad.validate().unwrap_err().to_string().contains("sim.max_samples"));
    bad.sim.max_samples = 2;
    bad.validate().unwrap();
    bad.sim.max_samples = config::MAX_SAMPLES;
    bad.validate().unwrap();
    bad.sim.max_samples = config::MAX_SAMPLES + 1;
    assert!(bad.validate().unwrap_err().to_string().contains("sim.max_samples must be <= 1048576"));
    let mut set = config::preset("ooo-small").unwrap();
    set.set("sim.max_samples", "128").unwrap();
    assert_eq!(set.sim.max_samples, 128);
}
