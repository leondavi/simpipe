//! Truthfulness of the per-micro-op pipeline records ("pipeview").
//!
//! Runs programs on every preset with a window large enough to hold the
//! whole run and checks every record against the timing model's own rules
//! and statistics.

use std::collections::{BTreeMap, HashMap};

use simpipe_core::config::{preset, CoreModel, MemDepPolicy, SimConfig};
use simpipe_core::cpu::FuTable;
use simpipe_core::pipeview::PipeRecord;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;
use simpipe_core::types::OpClass;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
const PRESETS: [&str; 7] =
    ["inorder-scalar", "inorder-dual", "simpipe-mt", "ooo-small", "ooo-medium", "ooo-large", "ideal"];

fn asm(name: &str) -> Program {
    Program::from_file(&format!("{ROOT}examples/riscv/{name}")).unwrap()
}

fn run(mut cfg: SimConfig, prog: &Program, cap: u32) -> (Simulation, SimStats) {
    cfg.sim.pipeview_capacity = cap;
    let mut sim = Simulation::new(cfg, prog, &[]).unwrap();
    let st = sim.run().unwrap();
    (sim, st)
}

#[derive(Default)]
struct Report(BTreeMap<&'static str, (u64, String)>);

impl Report {
    fn fail(&mut self, rule: &'static str, msg: impl FnOnce() -> String) {
        let e = self.0.entry(rule).or_insert_with(|| (0, msg()));
        e.0 += 1;
    }
    /// Print the violations; true if there were none.
    fn ok(&self) -> bool {
        for (rule, (n, msg)) in &self.0 {
            eprintln!("VIOLATION [{rule}] x{n}: {msg}");
        }
        self.0.is_empty()
    }
}

/// Check every record of a whole run (`full`: the window holds every record
/// and the program ran to completion, so totals must match the statistics).
fn audit(label: &str, cfg: &SimConfig, recs: &[PipeRecord], st: &SimStats, full: bool) -> Report {
    let mut rep = Report::default();
    let ooo = cfg.model == CoreModel::Ooo;
    let fus = FuTable::new(if ooo { &cfg.ooo.fus } else { &cfg.inorder.fus });
    let show = |r: &PipeRecord| format!("{} {:?}", label, r);
    let mut last_rt: HashMap<u32, (u64, u64, u8)> = HashMap::new();
    let mut per_cycle: HashMap<u64, u32> = HashMap::new();
    let mut last_alu: HashMap<u32, u64> = HashMap::new();
    let mut squashed: Vec<&PipeRecord> = Vec::new();
    let mut by_key: HashMap<(u32, u64, u8), Vec<&PipeRecord>> = HashMap::new();
    for r in recs {
        let s = r.stages;
        by_key.entry((r.tid, r.seq, r.uop_idx)).or_default().push(r);
        if r.disasm.is_empty() {
            rep.fail("disassembly present", || show(r));
        }
        let class = OpClass::from_name(&r.class).unwrap();
        if r.mem_latency != 0 && !matches!(class, OpClass::Load | OpClass::Atomic) {
            rep.fail("mem_latency only on loads", || show(r));
        }
        if r.mispredicted && !class.is_ctrl() {
            rep.fail("mispredicted only on control ops", || show(r));
        }
        if r.resolve != 0 && !r.mispredicted {
            rep.fail("resolve only on mispredicted branches", || show(r));
        }
        if r.mispredicted && !r.squashed {
            // OoO branches resolve when they complete, in-order ones at the
            // configured stage after issue.
            let want = if ooo { s[4] } else { s[3] + cfg.inorder.branch_resolve_stage as u64 };
            if r.resolve != want {
                rep.fail("mispredict resolves at the branch's resolve cycle", || format!("{} want {want}", show(r)));
            }
        }
        if r.squashed {
            squashed.push(r);
            // Stages are reached in order up to the flush.
            let reached: Vec<u64> = s[1..5].iter().copied().filter(|&c| c > 0).collect();
            if reached.windows(2).any(|w| w[0] > w[1]) || s[0] > reached.first().copied().unwrap_or(s[0]) {
                rep.fail("squashed: stages in order", || show(r));
            }
            if s[5] == 0 || reached.iter().any(|&c| c > s[5]) {
                rep.fail("squashed: no stage after the flush", || show(r));
            }
            continue;
        }
        // Every committed micro-op went through every stage of its model.
        let need: &[usize] = if ooo { &[1, 2, 3, 4, 5] } else { &[1, 3, 4, 5] };
        if need.iter().any(|&i| s[i] == 0) {
            rep.fail("committed: every stage reached", || show(r));
        }
        if !ooo && s[2] != 0 {
            rep.fail("in-order: no rename stage", || show(r));
        }
        let order: Vec<u64> = if ooo { s.to_vec() } else { vec![s[0], s[1], s[3], s[4], s[5]] };
        if order.windows(2).any(|w| w[0] > w[1]) {
            rep.fail("committed: F <= Dc <= Rn <= Is <= Cm <= Rt", || show(r));
        }
        // Execute duration.
        let exec = s[4].saturating_sub(s[3]);
        match class {
            OpClass::Load | OpClass::Atomic => {
                if exec != r.mem_latency as u64 {
                    rep.fail("load: execute == mem_latency", || show(r));
                }
                if r.mem_latency < fus.latency(class) {
                    rep.fail("load: mem_latency >= AGU latency", || show(r));
                }
            }
            OpClass::Nop if ooo => {
                if exec != 1 {
                    rep.fail("nop: one cycle", || show(r));
                }
            }
            _ => {
                if exec != fus.latency(class) as u64 {
                    rep.fail("execute == op-class latency", || format!("{} (latency {})", show(r), fus.latency(class)));
                }
            }
        }
        // Retire in program order per thread.
        if let Some(&(rt, seq, ui)) = last_rt.get(&r.tid) {
            if (r.seq, r.uop_idx) <= (seq, ui) {
                rep.fail("retire in program order", || show(r));
            }
            if s[5] < rt {
                rep.fail("retire cycles non-decreasing", || show(r));
            }
        }
        // x86 macro-fusion: a conditional branch right after a single-uop
        // ALU instruction may retire in that instruction's commit slot.
        let fused = ooo
            && cfg.ooo.macro_fusion
            && class == OpClass::Branch
            && r.uop_idx == 0
            && last_rt.get(&r.tid) == Some(&(s[5], r.seq.wrapping_sub(1), 0))
            && last_alu.get(&r.tid) == Some(&r.seq.wrapping_sub(1));
        last_rt.insert(r.tid, (s[5], r.seq, r.uop_idx));
        if class == OpClass::IntAlu && r.uop_idx == 0 {
            last_alu.insert(r.tid, r.seq);
        }
        if !fused {
            *per_cycle.entry(s[5]).or_default() += 1;
        }
    }
    // Fetch stays blocked after a mispredicted branch until it resolves and
    // the redirect penalty has passed: the thread's next micro-op in fetch
    // order is fetched no earlier.
    let penalty = if ooo { cfg.ooo.mispredict_penalty } else { cfg.inorder.mispredict_penalty } as u64;
    let mut next_of: HashMap<u32, Option<&PipeRecord>> = HashMap::new();
    for r in recs.iter().rev() {
        let next = next_of.get(&r.tid).copied().flatten();
        if r.mispredicted && !r.squashed {
            if let Some(n) = next {
                if n.stages[0] < r.resolve + penalty {
                    rep.fail("no fetch before resolve + penalty", || format!("{} next {:?}", show(r), n));
                }
            }
        }
        next_of.insert(r.tid, Some(r));
    }
    if ooo {
        let w = cfg.ooo.commit_width;
        if let Some((c, n)) = per_cycle.iter().find(|(_, &n)| n > w) {
            rep.fail("retire <= commit width per cycle", || format!("{label}: {n} retired at cycle {c} (width {w})"));
        }
    }
    // Squashed micro-ops are replayed: the same (thread, seq, uop) appears
    // again later, fetched no earlier than a redirect penalty after the flush.
    for r in &squashed {
        let all = &by_key[&(r.tid, r.seq, r.uop_idx)];
        let pos = all.iter().position(|x| std::ptr::eq(*x, *r)).unwrap();
        match all.get(pos + 1) {
            Some(n) => {
                if n.stages[0] < r.stages[5] + penalty {
                    rep.fail("replay fetched after flush + penalty", || format!("{} replay {:?}", show(r), n.stages));
                }
                if n.pc != r.pc || n.class != r.class || n.mispredicted != r.mispredicted {
                    rep.fail("replay is the same micro-op", || format!("{} replay {:?}", show(r), n));
                }
            }
            None if full => rep.fail("squashed micro-op is replayed", || show(r)),
            None => {}
        }
    }
    if full {
        let committed: Vec<&PipeRecord> = recs.iter().filter(|r| !r.squashed).collect();
        let uops: u64 = st.cores.iter().map(|c| c.uops).sum();
        if committed.len() as u64 != uops {
            rep.fail("committed records == uops", || format!("{label}: {} records, {uops} uops", committed.len()));
        }
        let sq: u64 = st.cores.iter().map(|c| c.squashed_uops).sum();
        if squashed.len() as u64 != sq {
            rep.fail("squashed records == squashed_uops", || format!("{label}: {} records, {sq} stat", squashed.len()));
        }
        let mp = committed.iter().filter(|r| r.mispredicted).count() as u64;
        let smp: u64 = st.cores.iter().map(|c| c.bpred.mispredicts).sum();
        if mp != smp {
            rep.fail("mispredicted records == bpred mispredicts", || format!("{label}: {mp} records, {smp} stat"));
        }
        let loads: Vec<&&PipeRecord> = committed.iter().filter(|r| r.class == "load" || r.class == "atomic").collect();
        let sl: u64 = st.cores.iter().map(|c| c.loads).sum();
        if loads.len() as u64 != sl {
            rep.fail("load records == loads", || format!("{label}: {} records, {sl} stat", loads.len()));
        }
        if !loads.is_empty() {
            let avg = loads.iter().map(|r| r.mem_latency as f64).sum::<f64>() / loads.len() as f64;
            let sa = st.cores[0].avg_load_latency;
            if st.cores.len() == 1 && (avg - sa).abs() > 1e-6 * sa.max(1.0) {
                rep.fail("mean load latency == avg_load_latency", || format!("{label}: {avg} records, {sa} stat"));
            }
        }
    }
    rep
}

#[test]
fn records_are_truthful_on_every_preset() {
    let progs = ["branchy.s", "dep_chain.s", "hello.s", "mlp.s", "store_forward.s", "pointer_chase.s"];
    let mut failures = Vec::new();
    for p in progs {
        let prog = asm(p);
        for name in PRESETS {
            let mut cfgs = vec![(name.to_string(), preset(name).unwrap())];
            if name.starts_with("ooo") {
                let mut c = preset(name).unwrap();
                let alt = match c.ooo.mem_dep {
                    MemDepPolicy::StoreSets => MemDepPolicy::Conservative,
                    _ => MemDepPolicy::StoreSets,
                };
                c.ooo.mem_dep = alt;
                cfgs.push((format!("{name}+{alt:?}"), c));
            }
            for (label, cfg) in cfgs {
                let (mut sim, st) = run(cfg.clone(), &prog, 1 << 22);
                let recs = sim.pipeview(0);
                assert!(st.exit_code == Some(0), "{p} on {label}: {}", st.stop_reason);
                let label = format!("{p} on {label}");
                if !audit(&label, &cfg, &recs, &st, true).ok() {
                    failures.push(label);
                }
            }
        }
    }
    assert!(failures.is_empty(), "violations in {failures:?}");
}

/// Straight-line microbenchmark: a dependent chain, independent ops, a load
/// followed by dependents, a store forwarding to a load, a correctly
/// predicted and a mispredicted branch.
const MICRO: &str = "
    .text
_start:
    li   t0, 0x20000
    li   t1, 5
    addi a0, a0, 1
    addi a0, a0, 1
    addi a0, a0, 1
    addi a1, a1, 1
    addi a2, a2, 1
    addi a3, a3, 1
    ld   a4, 0(t0)
    addi a5, a4, 1
    addi a6, a5, 1
    sd   t1, 64(t0)
    ld   a7, 64(t0)
    addi s1, a7, 1
    beqz t1, skip
    addi s2, s2, 1
skip:
    bnez t1, over
    addi s3, s3, 1
over:
    addi s4, s4, 1
    li   a0, 0
    li   a7, 93
    ecall
";

/// Records of a straight-line run, one per instruction, by disassembly.
fn micro(cfg: SimConfig) -> (Vec<PipeRecord>, SimStats) {
    let (mut sim, st) = run(cfg, &Program::RiscvAsm(MICRO.into()), 1024);
    let recs = sim.pipeview(0);
    assert_eq!(recs.len() as u64, st.insts, "one record per instruction, nothing squashed");
    (recs, st)
}

fn find<'a>(recs: &'a [PipeRecord], dis: &str, nth: usize) -> &'a PipeRecord {
    recs.iter().filter(|r| r.disasm.starts_with(dis)).nth(nth).unwrap_or_else(|| panic!("no `{dis}` #{nth}"))
}

#[derive(Clone, Copy)]
enum St {
    F = 0,
    Rn = 2,
    Is = 3,
    Cm = 4,
    Rt = 5,
}

fn at(r: &PipeRecord, s: St) -> u64 {
    r.stages[s as usize]
}

#[test]
fn ooo_records_match_the_analytic_timeline() {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.mem.perfect = true;
    let o = cfg.ooo.clone();
    let fus = FuTable::new(&o.fus);
    let (recs, _) = micro(cfg.clone());
    let alu = fus.latency(OpClass::IntAlu) as u64;
    use St::*;
    // Fetch -> rename is the front-end depth, decode is one cycle after fetch.
    for r in &recs {
        assert_eq!(r.stages[1], at(r, F) + 1, "{r:?}");
        if r.class != "system" {
            assert!(at(r, Rn) >= at(r, F) + o.frontend_latency as u64, "{r:?}");
        }
    }
    // Dependent chain: each add issues when its producer completes.
    let c: Vec<&PipeRecord> = (0..3).map(|k| find(&recs, "addi a0, a0, 1", k)).collect();
    for w in c.windows(2) {
        assert_eq!(at(w[1], Is), at(w[0], Cm), "{:?} -> {:?}", w[0], w[1]);
        assert_eq!(at(w[1], Cm) - at(w[1], Is), alu);
    }
    // Independent ops issue together (no dependency, enough ALUs).
    let ind: Vec<u64> =
        ["addi a1, a1, 1", "addi a2, a2, 1", "addi a3, a3, 1"].iter().map(|d| at(find(&recs, d, 0), Is)).collect();
    assert!(ind.iter().all(|&c| c == ind[0]), "independent issue {ind:?}");
    // Load (perfect L1: AGU + hit latency) and its dependents.
    let ld = find(&recs, "ld a4, 0(t0)", 0);
    let lat = (fus.latency(OpClass::Load) + cfg.mem.l1d.hit_latency) as u64;
    assert_eq!((at(ld, Cm) - at(ld, Is), ld.mem_latency as u64), (lat, lat), "{ld:?}");
    let a5 = find(&recs, "addi a5, a4, 1", 0);
    let a6 = find(&recs, "addi a6, a5, 1", 0);
    assert_eq!(at(a5, Is), at(ld, Cm));
    assert_eq!(at(a6, Is), at(a5, Cm));
    // Store-to-load forwarding: AGU + forward latency, after the store data.
    let sd = find(&recs, "sd t1, 64(t0)", 0);
    let ld2 = find(&recs, "ld a7, 64(t0)", 0);
    let fwd = (at(ld2, Is) + fus.latency(OpClass::Load) as u64 + o.store_forward_latency as u64).max(at(sd, Cm) + 1);
    assert_eq!(at(ld2, Cm), fwd, "{sd:?} -> {ld2:?}");
    assert_eq!(ld2.mem_latency as u64, at(ld2, Cm) - at(ld2, Is));
    // The mispredicted branch resolves when it completes; fetch restarts a
    // penalty later.
    let br = find(&recs, "bnez t1,", 0);
    assert!(br.mispredicted && !find(&recs, "beqz t1,", 0).mispredicted, "{br:?}");
    assert_eq!(br.resolve, at(br, Cm));
    let next = find(&recs, "addi s4, s4, 1", 0);
    assert_eq!(at(next, F), br.resolve + o.mispredict_penalty as u64, "{br:?} -> {next:?}");
    // Commit: in order, at or after completion, at most commit_width per
    // cycle, as early as possible.
    let mut prev = 0u64;
    let mut group = 0u32;
    for r in &recs {
        let mut t = at(r, Cm).max(prev);
        if t == prev && group == o.commit_width {
            t += 1;
        }
        group = if t == prev { group + 1 } else { 1 };
        assert_eq!(at(r, Rt), t, "{r:?}");
        prev = t;
    }
}

#[test]
fn inorder_records_match_the_analytic_timeline() {
    let mut cfg = preset("inorder-scalar").unwrap();
    cfg.mem.perfect = true;
    let io = cfg.inorder.clone();
    assert!(io.forwarding);
    let fus = FuTable::new(&io.fus);
    let (recs, _) = micro(cfg.clone());
    use St::*;
    let stages = io.execute_stages as u64;
    let mut last_commit = 0;
    let mut prev_issue = 0;
    for r in &recs {
        assert_eq!(at(r, Rn), 0, "no rename stage: {r:?}");
        // Scalar: one issue per cycle, in order.
        assert!(at(r, Is) > prev_issue || prev_issue == 0, "{r:?}");
        prev_issue = at(r, Is);
        // Commit after the execute stages and the result, in order.
        let want = last_commit.max(at(r, Cm)).max(at(r, Is) + stages);
        assert_eq!(at(r, Rt), want, "{r:?}");
        last_commit = want;
    }
    let c: Vec<&PipeRecord> = (0..3).map(|k| find(&recs, "addi a0, a0, 1", k)).collect();
    for w in c.windows(2) {
        assert_eq!(at(w[1], Is), at(w[0], Cm), "forwarding: {:?} -> {:?}", w[0], w[1]);
    }
    let ld = find(&recs, "ld a4, 0(t0)", 0);
    let lat = (fus.latency(OpClass::Load) + cfg.mem.l1d.hit_latency) as u64;
    assert_eq!((at(ld, Cm) - at(ld, Is), ld.mem_latency as u64), (lat, lat), "{ld:?}");
    assert_eq!(at(find(&recs, "addi a5, a4, 1", 0), Is), at(ld, Cm));
    let br = find(&recs, "bnez t1,", 0);
    assert!(br.mispredicted);
    assert_eq!(br.resolve, at(br, Is) + io.branch_resolve_stage as u64);
    let next = find(&recs, "addi s4, s4, 1", 0);
    assert_eq!(at(next, F), br.resolve + io.mispredict_penalty as u64, "{br:?} -> {next:?}");
}

#[test]
fn a_cache_missing_load_holds_its_dependents() {
    for name in ["ooo-medium", "inorder-dual"] {
        let cfg = preset(name).unwrap();
        let (recs, st) = micro(cfg);
        let ld = find(&recs, "ld a4, 0(t0)", 0);
        let a5 = find(&recs, "addi a5, a4, 1", 0);
        assert!(ld.mem_latency >= 20, "{name}: cold load must miss: {ld:?}");
        assert_eq!(at(ld, St::Cm) - at(ld, St::Is), ld.mem_latency as u64);
        assert_eq!(at(a5, St::Is), at(ld, St::Cm), "{name}");
        // The record's latency is what the statistics average.
        let loads: Vec<&PipeRecord> = recs.iter().filter(|r| r.class == "load").collect();
        let avg = loads.iter().map(|r| r.mem_latency as f64).sum::<f64>() / loads.len() as f64;
        assert!((avg - st.cores[0].avg_load_latency).abs() < 1e-9, "{name}");
    }
}

/// One instruction rebuilt from a Kanata log.
#[derive(Debug, Default)]
struct KInst {
    start: u64,
    seq: u64,
    tid: u32,
    label: String,
    stages: Vec<(String, u64)>,
    end: Option<(u64, u8)>,
}

/// Parse a Kanata 0004 log, checking its syntax and command order.
fn parse_kanata(log: &str) -> Vec<KInst> {
    let mut lines = log.lines();
    assert_eq!(lines.next(), Some("Kanata\t0004"), "header");
    let first = lines.next().expect("C= line");
    let mut cycle: u64 = first.strip_prefix("C=\t").expect("C= line").parse().unwrap();
    let mut insts: Vec<KInst> = Vec::new();
    for (n, l) in lines.enumerate() {
        let f: Vec<&str> = l.split('\t').collect();
        let id = |k: usize| -> usize { f[k].parse().unwrap_or_else(|_| panic!("line {n}: bad id in `{l}`")) };
        match f[0] {
            "C" => {
                assert_eq!(f.len(), 2, "{l}");
                let d: u64 = f[1].parse().unwrap();
                assert!(d > 0, "zero cycle delta: {l}");
                cycle += d;
            }
            "I" => {
                assert_eq!(f.len(), 4, "{l}");
                assert_eq!(id(1), insts.len(), "ids are introduced in order: {l}");
                insts.push(KInst {
                    start: cycle,
                    seq: f[2].parse().unwrap(),
                    tid: f[3].parse().unwrap(),
                    ..Default::default()
                });
            }
            "L" => {
                assert_eq!(f.len(), 4, "{l}");
                let i = &mut insts[id(1)];
                assert!(i.end.is_none(), "command after retire: {l}");
                match f[2] {
                    "0" => i.label.push_str(f[3]),
                    "1" => {}
                    t => panic!("label type {t}: {l}"),
                }
            }
            "S" | "E" => {
                assert_eq!(f.len(), 4, "{l}");
                assert_eq!(f[2], "0", "lane: {l}");
                let i = &mut insts[id(1)];
                assert!(i.end.is_none(), "command after retire: {l}");
                assert!(simpipe_core::pipeview::STAGES.contains(&f[3]), "stage name: {l}");
                if f[0] == "S" {
                    i.stages.push((f[3].to_string(), cycle));
                }
            }
            "R" => {
                assert_eq!(f.len(), 4, "{l}");
                let i = &mut insts[id(1)];
                assert!(i.end.is_none(), "retired twice: {l}");
                let t: u8 = f[3].parse().unwrap();
                assert!(t <= 1, "retire type: {l}");
                i.end = Some((cycle, t));
            }
            "W" => {}
            c => panic!("unknown command `{c}` in `{l}`"),
        }
    }
    insts
}

/// The Kanata log rebuilds exactly the recorded timelines.
fn kanata_round_trip(label: &str, recs: &[PipeRecord], log: &str) {
    let insts = parse_kanata(log);
    assert_eq!(insts.len(), recs.len(), "{label}");
    for (k, r) in insts.iter().zip(recs) {
        assert_eq!((k.start, k.seq, k.tid), (r.stages[0], r.seq, r.tid), "{label}: {r:?}");
        assert!(k.label.starts_with(&format!("{:x}: {}", r.pc, r.disasm)), "{label}: {} vs {r:?}", k.label);
        let want: Vec<(String, u64)> = r
            .reached_stages()
            .filter(|&(s, _)| s < 5)
            .map(|(s, c)| (simpipe_core::pipeview::STAGES[s].to_string(), c))
            .collect();
        assert_eq!(k.stages, want, "{label}: {r:?}");
        let end = if r.reached(5) { r.stages[5] } else { want.last().unwrap().1 + 1 };
        assert_eq!(k.end, Some((end, r.squashed as u8)), "{label}: {r:?}");
    }
}

#[test]
fn kanata_log_round_trips() {
    let progs = [
        ("store_forward.s", "ooo-medium"),
        ("branchy.s", "ooo-small"),
        ("hello.s", "inorder-scalar"),
        ("dep_chain.s", "simpipe-mt"),
        ("mlp.s", "ideal"),
    ];
    for (p, name) in progs {
        let cap = if p == "store_forward.s" { 1 << 16 } else { 3000 };
        let (mut sim, _) = run(preset(name).unwrap(), &asm(p), cap);
        let recs = sim.pipeview(0);
        let log = sim.kanata(0);
        kanata_round_trip(&format!("{p} on {name}"), &recs, &log);
        if p == "store_forward.s" {
            assert!(recs.iter().any(|r| r.squashed), "the window should hold squashes");
            assert!(log.lines().any(|l| l.starts_with('R') && l.ends_with("\t1")), "flushes are type 1");
        }
    }
    // x86: cracked instructions label their micro-ops.
    let prog = Program::from_file(&format!("{ROOT}examples/bin/x86/embench-crc32")).unwrap();
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.sim.pipeview_capacity = 4000;
    cfg.sim.max_insts = 20_000;
    let mut sim = Simulation::new(cfg, &prog, &[]).unwrap();
    sim.run().unwrap();
    let recs = sim.pipeview(0);
    let log = sim.kanata(0);
    kanata_round_trip("x86 crc32", &recs, &log);
    assert!(log.contains("[uop 1]"), "multi-uop instructions are labelled");
}

/// Each record names the micro-op the frontend emitted for its
/// (seq, uop_idx): same PC, class and disassembly, for both ISAs.
#[test]
fn records_name_the_right_instruction() {
    let x86 = Program::from_file(&format!("{ROOT}examples/bin/x86/embench-md5sum")).unwrap();
    let rv = Program::from_file(&format!("{ROOT}examples/bin/riscv/embench-md5sum")).unwrap();
    for (label, prog, name) in [
        ("x86 md5sum", &x86, "ooo-medium"),
        ("x86 md5sum", &x86, "inorder-dual"),
        ("riscv md5sum", &rv, "ooo-large"),
        ("riscv md5sum", &rv, "simpipe-mt"),
    ] {
        const N: u64 = 30_000;
        let (mut fe, _) = prog.frontend(&["bench".to_string()], &[], false).unwrap();
        let mut stream: Vec<(u64, Vec<OpClass>, String)> = Vec::new();
        let mut out = Vec::new();
        while (stream.len() as u64) < N + 64 {
            out.clear();
            if !fe.step(&mut out).unwrap() {
                break;
            }
            let pc = out[0].pc;
            stream.push((pc, out.iter().map(|u| u.class).collect(), fe.disasm(pc).0));
        }
        let mut cfg = preset(name).unwrap();
        cfg.sim.max_insts = N;
        cfg.sim.pipeview_capacity = 1 << 20;
        let mut sim = Simulation::new(cfg, prog, &["bench".to_string()]).unwrap();
        sim.run().unwrap();
        let recs = sim.pipeview(0);
        assert!(recs.len() as u64 >= N, "{label}");
        let mut multi = 0;
        for r in &recs {
            let (pc, classes, dis) = &stream[r.seq as usize];
            assert_eq!(r.pc, *pc, "{label} on {name}: {r:?}");
            assert_eq!(r.class, classes[r.uop_idx as usize].name(), "{label} on {name}: {r:?}");
            assert_eq!(&r.disasm, dis, "{label} on {name}: {r:?}");
            multi += usize::from(r.uop_idx > 0);
        }
        if label.starts_with("x86") {
            assert!(multi > 0, "x86 cracks some instructions");
        }
    }
}

/// The ring keeps exactly the newest records: a small window is the tail
/// (in commit order) of a large one, without duplicates or gaps.
#[test]
fn small_window_is_the_tail_of_a_large_one() {
    for name in ["ooo-medium", "inorder-dual"] {
        let (mut big, _) = run(preset(name).unwrap(), &asm("dep_chain.s"), 1 << 20);
        let (mut small, _) = run(preset(name).unwrap(), &asm("dep_chain.s"), 777);
        let mut all = big.pipeview(0);
        let tail = small.pipeview(0);
        assert_eq!(tail.len(), 777);
        // Push order: commit order for the out-of-order core (nothing is
        // squashed here), issue order for the in-order one.
        let push = |r: &PipeRecord| if name.starts_with("ooo") { (r.stages[5], r.seq) } else { (r.stages[3], r.seq) };
        all.sort_by_key(push);
        let mut want = all[all.len() - 777..].to_vec();
        want.sort_by_key(|r| r.fetch_order());
        assert_eq!(tail, want, "{name}");
        let keys: std::collections::HashSet<_> = tail.iter().map(|r| r.key()).collect();
        assert_eq!(keys.len(), tail.len(), "unique records");
    }
}

#[test]
fn elf_records_are_truthful_on_every_preset() {
    let mut failures = Vec::new();
    for bin in
        ["riscv/coremark", "riscv/embench-nettle-aes", "x86/coremark", "x86/embench-huffbench", "x86/embench-wikisort"]
    {
        let prog = Program::from_file(&format!("{ROOT}examples/bin/{bin}")).unwrap();
        for name in PRESETS {
            let mut cfg = preset(name).unwrap();
            cfg.sim.max_insts = 25_000;
            cfg.sim.pipeview_capacity = 1 << 20;
            let mut sim = Simulation::new(cfg.clone(), &prog, &["bench".to_string()]).unwrap();
            let st = sim.run().unwrap();
            let recs = sim.pipeview(0);
            let label = format!("{bin} on {name}");
            if !audit(&label, &cfg, &recs, &st, false).ok() {
                failures.push(label);
            }
        }
    }
    assert!(failures.is_empty(), "violations in {failures:?}");
}

/// Records carry the global hardware-thread id, so a multi-program run on a
/// second multithreaded core disassembles each thread's own program.
#[test]
fn records_of_a_second_mt_core_use_global_thread_ids() {
    let progs = [asm("hello.s"), asm("dep_chain.s")];
    let mut cfg = preset("simpipe-mt").unwrap();
    cfg.cores = 2;
    cfg.sim.pipeview_capacity = 1 << 20;
    let mut sim = Simulation::new_multi(cfg, &progs, &[]).unwrap();
    let st = sim.run().unwrap();
    let tids: Vec<u32> = st.cores[1].threads.iter().map(|t| t.tid).collect();
    assert_eq!(tids, [4, 5, 6, 7]);
    let recs = sim.pipeview(1);
    let seen: std::collections::BTreeSet<u32> = recs.iter().map(|r| r.tid).collect();
    assert_eq!(seen.into_iter().collect::<Vec<_>>(), tids);
    // Threads alternate between the programs (both start at the same PC).
    let listing = |p: &Program| -> HashMap<u64, String> {
        let (mut fe, _) = p.frontend(&[], &[], false).unwrap();
        let mut out = Vec::new();
        let mut m = HashMap::new();
        while fe.step(&mut out).unwrap() {
            let pc = out.last().unwrap().pc;
            m.insert(pc, fe.disasm(pc).0);
        }
        m
    };
    let lists = [listing(&progs[0]), listing(&progs[1])];
    for r in &recs {
        let want = &lists[(r.tid % 2) as usize][&r.pc];
        assert_eq!(&r.disasm, want, "{r:?}");
    }
}
