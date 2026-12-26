//! The Power colour mode of the Architecture tab: blocks coloured by their
//! share of the energy spent in the window (live or whole run), from the
//! first-order energy model of `simpipe_core::energy`.
//!
//! Each energy component (`fetch`, `rob`, `fu.alu`, `l1d`, `cu.alu`, ...)
//! goes to the blocks of the scene that stand for it, shared evenly among
//! them; components without a block of their own (the clock, structures a
//! view does not draw) are shared among the blocks of their core, CU or
//! memory side in proportion to the blocks' own energy, so every component
//! is counted exactly once. Tiles drawn as frames around a miniature carry
//! no power of their own (their blocks do). The block with the most power
//! is drawn hottest and the others in proportion.

use std::collections::HashMap;

use simpipe_core::config::{CoreModel, SimConfig};
use simpipe_core::energy::EnergyReport;
use simpipe_core::gpu::GpuConfig;

use super::metrics::{is_part_of, level_name, CpuCtr, GpuCtr, Reading};
use super::model::{Probe, Scene};

/// Cumulative energy of every component at a snapshot; the difference of
/// two snapshots is the energy of the interval between them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnergyCtr {
    pub parts: Vec<(String, f64)>,
    pub seconds: f64,
}

impl EnergyCtr {
    pub fn from_report(r: &EnergyReport) -> Self {
        EnergyCtr { parts: r.components.iter().map(|c| (c.name.clone(), c.total_j())).collect(), seconds: r.seconds }
    }

    /// The energy of the interval from `prev` to `self`.
    pub fn since(&self, prev: &EnergyCtr) -> EnergyCtr {
        let old: HashMap<&str, f64> = prev.parts.iter().map(|(n, e)| (n.as_str(), *e)).collect();
        EnergyCtr {
            parts: self
                .parts
                .iter()
                .map(|(n, e)| (n.clone(), (e - old.get(n.as_str()).unwrap_or(&0.0)).max(0.0)))
                .collect(),
            seconds: (self.seconds - prev.seconds).max(0.0),
        }
    }

    #[cfg(test)]
    pub fn get(&self, name: &str) -> f64 {
        self.parts.iter().filter(|(n, _)| n == name).map(|(_, e)| e).sum()
    }

    pub fn total(&self) -> f64 {
        self.parts.iter().map(|(_, e)| e).sum()
    }

    /// Average power of the interval, in watts.
    pub fn watts(&self) -> f64 {
        if self.seconds > 0.0 {
            self.total() / self.seconds
        } else {
            0.0
        }
    }
}

/// The part of the machine a block or an energy component belongs to: a
/// core (a CU on the GPU) or the shared memory side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    Core(u16),
    Uncore,
}

/// Where a block's power comes from.
#[derive(Clone, Debug, PartialEq)]
enum Claim {
    /// No energy component of its own (labels, the in-order execute
    /// stages, the interconnect, which the energy model does not price).
    None(Option<Group>),
    /// A tile drawn as a frame around its own blocks: neutral, its energy
    /// (on the hover card) is the whole group's.
    Frame(Group),
    /// Energy components, each shared equally by the blocks claiming it.
    Parts(Group, Vec<String>),
    /// The group's energy no other block of the scene claims (a core or CU
    /// tile drawn as one block).
    Rest(Group),
}

/// An energy component of the window, assigned to a group (GPU components
/// are split among the CUs, DRAM among its channels).
struct Instance {
    name: String,
    group: Group,
    joules: f64,
}

/// Give every block its energy. Each component goes to the blocks that
/// claim it; a component no block claims (the clock, a structure the view
/// does not draw) goes to the group's `Rest` block, or else is spread over
/// the group's blocks in proportion to their own energy. Groups with no
/// block in the view (other cores, in a core view) are left out. So the
/// blocks other than frames sum to the energy of the groups on show, each
/// component counted once. Readings scale to the hottest block.
fn distribute(claims: &[Claim], inst: &[Instance]) -> (Vec<Reading>, Vec<f64>) {
    let index: HashMap<&str, usize> = inst.iter().enumerate().map(|(i, c)| (c.name.as_str(), i)).collect();
    let mut count = vec![0usize; inst.len()];
    for c in claims {
        if let Claim::Parts(_, names) = c {
            for n in names {
                if let Some(&i) = index.get(n.as_str()) {
                    count[i] += 1;
                }
            }
        }
    }
    let mut e: Vec<f64> = claims
        .iter()
        .map(|c| match c {
            Claim::Parts(_, names) => {
                names.iter().filter_map(|n| index.get(n.as_str())).map(|&i| inst[i].joules / count[i] as f64).sum()
            }
            _ => 0.0,
        })
        .collect();
    let mut groups: Vec<Group> = claims
        .iter()
        .filter_map(|c| match c {
            Claim::Parts(g, _) | Claim::Rest(g) => Some(*g),
            _ => None,
        })
        .collect();
    groups.sort();
    groups.dedup();
    for g in groups {
        let left: f64 = inst.iter().zip(&count).filter(|(c, &n)| c.group == g && n == 0).map(|(c, _)| c.joules).sum();
        let rest: Vec<usize> = (0..claims.len()).filter(|&i| claims[i] == Claim::Rest(g)).collect();
        if !rest.is_empty() {
            for &i in &rest {
                e[i] += left / rest.len() as f64;
            }
            continue;
        }
        let own: Vec<usize> =
            (0..claims.len()).filter(|&i| matches!(&claims[i], Claim::Parts(h, _) if *h == g)).collect();
        let sum: f64 = own.iter().map(|&i| e[i]).sum();
        for &i in &own {
            e[i] += if sum > 0.0 { left * e[i] / sum } else { left / own.len() as f64 };
        }
    }
    let max = e
        .iter()
        .zip(claims)
        .filter(|(_, c)| matches!(c, Claim::Parts(..) | Claim::Rest(_)))
        .fold(0.0, |m, (x, _)| x.max(m));
    let util =
        e.iter().map(|&x| Reading { util: if max > 0.0 { (x / max) as f32 } else { 0.0 }, extra: None }).collect();
    // Frames report their whole group (not drawn hot, not in the scale).
    for (i, c) in claims.iter().enumerate() {
        if let Claim::Frame(g) = c {
            e[i] = inst.iter().filter(|x| x.group == *g).map(|x| x.joules).sum();
        }
    }
    (util, e)
}

/// Energy of the groups that have a block in the view (what the blocks
/// other than frames sum to).
#[cfg(test)]
fn view_total(claims: &[Claim], inst: &[Instance]) -> f64 {
    let groups: Vec<Group> = claims
        .iter()
        .filter_map(|c| match c {
            Claim::Parts(g, _) | Claim::Rest(g) => Some(*g),
            _ => None,
        })
        .collect();
    inst.iter().filter(|c| groups.contains(&c.group)).map(|c| c.joules).sum()
}

/// Split `joules` into `name#c` instances by the channels' shares of
/// `weights` (equal shares when they are all zero).
fn split_channels(out: &mut Vec<Instance>, name: &str, joules: f64, weights: &[u64], channels: usize) {
    let n = channels.max(1);
    let total: u64 = weights.iter().sum();
    for c in 0..n {
        let w = if total > 0 { weights.get(c).copied().unwrap_or(0) as f64 / total as f64 } else { 1.0 / n as f64 };
        out.push(Instance { name: format!("{name}#{c}"), group: Group::Uncore, joules: joules * w });
    }
}

/// Names of the DRAM instances.
/// Cache level number of a level key.
fn cache_lvl(key: &str) -> u8 {
    match key {
        "l1i" => 0,
        "l1d" => 1,
        "l2" => 2,
        _ => 3,
    }
}

fn dram_parts(channels: usize) -> Vec<String> {
    (0..channels.max(1)).map(|c| format!("dram#{c}")).collect()
}

/// Energy components of core `k` (with the `.k` suffix of multi-core runs).
fn core_part(cfg: &SimConfig, base: &str, k: u16) -> String {
    if cfg.cores > 1 {
        format!("{base}.{k}")
    } else {
        base.to_string()
    }
}

/// Group of a CPU energy component.
fn cpu_group(cfg: &SimConfig, name: &str) -> Group {
    if name == "dram" || is_part_of(name, level_name(cfg, 3)) {
        return Group::Uncore;
    }
    if cfg.cores <= 1 {
        return Group::Core(0);
    }
    match name.rsplit_once('.').and_then(|(_, k)| k.parse::<u16>().ok()) {
        Some(k) => Group::Core(k),
        None => Group::Uncore,
    }
}

/// Power readings of the CPU scene's blocks, and each block's energy (J).
pub fn cpu_targets(cfg: &SimConfig, w: &CpuCtr, scene: &Scene) -> (Vec<Reading>, Vec<f64>) {
    let (claims, inst) = cpu_claims(cfg, w, scene);
    distribute(&claims, &inst)
}

fn cpu_claims(cfg: &SimConfig, w: &CpuCtr, scene: &Scene) -> (Vec<Claim>, Vec<Instance>) {
    let e = &w.energy;
    let channels = cfg.mem.dram.channels.max(1) as usize;
    let mut inst = Vec::new();
    for (name, j) in &e.parts {
        if name == "dram" {
            split_channels(&mut inst, "dram", *j, &w.dram.ch_busy, channels);
        } else {
            inst.push(Instance { name: name.clone(), group: cpu_group(cfg, name), joules: *j });
        }
    }
    let ooo = cfg.model == CoreModel::Ooo;
    let fus = if ooo { &cfg.ooo.fus } else { &cfg.inorder.fus };
    // With perfect memory: the DRAM and any cache the report prices.
    let mem_parts: Vec<String> = inst
        .iter()
        .filter(|c| {
            c.name.starts_with("dram#")
                || ["l1i", "l1d", "l2", "l3"].iter().any(|l| is_part_of(&c.name, level_name(cfg, cache_lvl(l))))
        })
        .map(|c| c.name.clone())
        .collect();
    let l3 = level_name(cfg, 3).to_string();
    let l3_parts: Vec<String> = e.parts.iter().filter(|(n, _)| is_part_of(n, &l3)).map(|(n, _)| n.clone()).collect();
    let parts = |k: u16, bases: &[&str]| {
        let names = bases.iter().map(|b| core_part(cfg, b, k)).collect();
        Claim::Parts(Group::Core(k), names)
    };
    let claims = scene
        .blocks
        .iter()
        .map(|b| match b.probe {
            Probe::DirPred(k) | Probe::Btb(k) | Probe::Ras(k) => parts(k, &["bpred"]),
            Probe::Fetch(k) | Probe::FetchQueue(k) => parts(k, &["fetch"]),
            // In-order cores fetch and decode in the same lanes.
            Probe::DecodeLane(k, _) if !ooo => parts(k, &["fetch", "decode"]),
            Probe::DecodeLane(k, _) => parts(k, &["decode"]),
            Probe::RenameLane(k, _) => parts(k, &["rename"]),
            Probe::Rob(k) => parts(k, &["rob"]),
            Probe::Commit(k) => parts(k, &["commit"]),
            Probe::Iq(k) | Probe::IssueLane(k, _) => parts(k, &["iq"]),
            Probe::Lq(k) | Probe::Sq(k) | Probe::StoreBuffer(k) => parts(k, &["lsq"]),
            Probe::IntRegs(k) | Probe::FpRegs(k) | Probe::VecRegs(k) | Probe::Thread(k, _) => parts(k, &["regfile"]),
            Probe::Port(k, pool, _) => match fus.get(pool as usize) {
                Some(p) => parts(k, &[&format!("fu.{}", p.name)]),
                None => Claim::None(Some(Group::Core(k))),
            },
            // The functional units' energy is in their own columns.
            Probe::ExecStage(k, _) => Claim::None(Some(Group::Core(k))),
            Probe::Cache(_, 3) => Claim::Parts(Group::Uncore, l3_parts.clone()),
            Probe::Cache(k, lvl) => {
                let base = level_name(cfg, lvl);
                let name = if cfg.cores > 1 { format!("{base}.{k}") } else { base.to_string() };
                Claim::Parts(Group::Core(k), vec![name])
            }
            Probe::L3Slice(i) => Claim::Parts(Group::Uncore, vec![format!("{l3}.{i}")]),
            Probe::Dram => Claim::Parts(Group::Uncore, dram_parts(channels)),
            Probe::DramChannel(c) => Claim::Parts(Group::Uncore, vec![format!("dram#{c}")]),
            Probe::Noc | Probe::NocLink(_) | Probe::Directory | Probe::Router(_) => Claim::None(Some(Group::Uncore)),
            Probe::PerfectMem(k) if k != u16::MAX => Claim::None(Some(Group::Core(k))),
            // The perfect memory stands for the whole memory side.
            Probe::PerfectMem(_) => Claim::Parts(Group::Uncore, mem_parts.clone()),
            Probe::Core(k) if b.frame => Claim::Frame(Group::Core(k)),
            Probe::Core(k) => Claim::Rest(Group::Core(k)),
            _ => Claim::None(None),
        })
        .collect();
    (claims, inst)
}

/// Power readings of the GPU scene's blocks, and each block's energy (J).
/// The launch's energy is per device: a CU's part of a pipeline's energy
/// is its share of that pipeline's busy cycles, of the clock an equal
/// share, of the L1 its share of the L1 accesses, and of the other CU
/// components its share of the SG instructions (equal shares when idle).
/// A sliced L2's energy is split among the slices by their accesses, the
/// DRAM's among the channels by their busy cycles.
pub fn gpu_targets(cfg: &GpuConfig, w: &GpuCtr, scene: &Scene) -> (Vec<Reading>, Vec<f64>) {
    let (claims, inst) = gpu_claims(cfg, w, scene);
    distribute(&claims, &inst)
}

const PIPE_PARTS: [&str; 4] = ["cu.alu", "cu.sfu", "cu.ldst", "cu.matrix"];

fn gpu_claims(cfg: &GpuConfig, w: &GpuCtr, scene: &Scene) -> (Vec<Claim>, Vec<Instance>) {
    let e = &w.energy;
    let n = (cfg.num_sms.max(1) as usize).max(w.cus.len());
    let shares = |of: &dyn Fn(usize) -> u64| -> Vec<f64> {
        let total: u64 = (0..n).map(of).sum();
        (0..n).map(|i| if total > 0 { of(i) as f64 / total as f64 } else { 1.0 / n as f64 }).collect()
    };
    let insts = shares(&|i| w.cus.get(i).map_or(0, |c| c.sg_insts));
    let l1 = shares(&|i| w.cus.get(i).map_or(0, |c| c.l1_accesses));
    let equal = vec![1.0 / n as f64; n];
    let pipe: Vec<Vec<f64>> =
        (0..4).map(|k| shares(&|i| w.cus.get(i).map_or(0, |c| c.pipes[k].iter().sum::<u64>()))).collect();
    let channels = cfg.dram.channels.max(1) as usize;
    let slices = w.slices.len();
    let mut inst = Vec::new();
    for (name, j) in &e.parts {
        let split = match name.as_str() {
            "l1" => Some(&l1),
            "cu.clock" => Some(&equal),
            x if PIPE_PARTS.contains(&x) => PIPE_PARTS.iter().position(|p| *p == x).map(|k| &pipe[k]),
            x if x.starts_with("cu.") => Some(&insts),
            _ => None,
        };
        match (split, name.as_str()) {
            (Some(sh), _) => {
                for (i, f) in sh.iter().enumerate() {
                    inst.push(Instance { name: format!("{name}@{i}"), group: Group::Core(i as u16), joules: j * f });
                }
            }
            (None, "dram") => split_channels(&mut inst, "dram", *j, &w.dram.ch_busy, channels),
            (None, "l2") if slices > 1 => {
                let acc: Vec<u64> = w.slices.iter().map(|s| s[0]).collect();
                split_channels(&mut inst, "l2", *j, &acc, slices);
            }
            _ => inst.push(Instance { name: name.clone(), group: Group::Uncore, joules: *j }),
        }
    }
    let l2_parts: Vec<String> = inst.iter().filter(|c| is_part_of_l2(&c.name)).map(|c| c.name.clone()).collect();
    let cu = |i: u16, base: &str| Claim::Parts(Group::Core(i), vec![format!("{base}@{i}")]);
    let claims = scene
        .blocks
        .iter()
        .map(|b| match b.probe {
            Probe::Cu(i) if b.frame => Claim::Frame(Group::Core(i)),
            Probe::Cu(i) => Claim::Rest(Group::Core(i)),
            Probe::Sched(i, _) | Probe::SgSlots(i) => cu(i, "cu.issue"),
            Probe::Pipe(i, k, _) | Probe::PipeKind(i, k) => cu(i, PIPE_PARTS[k.min(3) as usize]),
            Probe::RegFile(i) => cu(i, "cu.regfile"),
            Probe::LocalMem(i) => cu(i, "cu.local"),
            Probe::L1(i) => cu(i, "l1"),
            Probe::Barrier(i) | Probe::FlowCuMem(i) | Probe::FlowCuL2(i) => Claim::None(Some(Group::Core(i))),
            Probe::L2 => Claim::Parts(Group::Uncore, l2_parts.clone()),
            Probe::L2Slice(s) => Claim::Parts(Group::Uncore, vec![format!("l2#{s}")]),
            Probe::Xbar => Claim::Parts(Group::Uncore, vec!["xbar".into()]),
            Probe::GpuDram => Claim::Parts(Group::Uncore, dram_parts(channels)),
            Probe::DramChannel(c) => Claim::Parts(Group::Uncore, vec![format!("dram#{c}")]),
            _ => Claim::None(None),
        })
        .collect();
    (claims, inst)
}

/// Whether a GPU instance is (a slice of) the L2.
fn is_part_of_l2(name: &str) -> bool {
    name == "l2" || name.strip_prefix("l2#").is_some()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use simpipe_core::energy::EnergyComponent;

    fn report(parts: &[(&str, f64)], seconds: f64) -> EnergyReport {
        EnergyReport {
            seconds,
            components: parts
                .iter()
                .map(|(n, j)| EnergyComponent { name: n.to_string(), dynamic_j: *j, static_j: 0.0 })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn interval_energy_is_the_difference_of_snapshots() {
        let a = EnergyCtr::from_report(&report(&[("fetch", 1.0), ("l1d", 2.0)], 1.0));
        let b = EnergyCtr::from_report(&report(&[("fetch", 1.5), ("l1d", 4.0)], 2.0));
        let d = b.since(&a);
        assert_eq!((d.get("fetch"), d.get("l1d"), d.seconds), (0.5, 2.0, 1.0));
        assert!((d.watts() - 2.5).abs() < 1e-12);
    }

    #[test]
    fn components_are_shared_and_unclaimed_energy_stays_in_its_group() {
        let core = Group::Core(0);
        let i = |n: &str, g: Group, j: f64| Instance { name: n.into(), group: g, joules: j };
        let inst = [
            i("decode", core, 4.0),
            i("l1d", core, 4.0),
            i("clock", core, 8.0),
            i("dram", Group::Uncore, 2.0),
            i("fetch.1", Group::Core(1), 5.0),
        ];
        let p = |g: Group, n: &[&str]| Claim::Parts(g, n.iter().map(|s| s.to_string()).collect());
        let claims = vec![
            p(core, &["decode"]),
            p(core, &["decode"]),
            p(core, &["l1d"]),
            Claim::None(Some(core)),
            p(Group::Uncore, &["dram"]),
            Claim::Frame(core),
        ];
        let (r, e) = distribute(&claims, &inst);
        // Decode is shared by its two lanes; the clock (claimed by no block)
        // is spread over core 0's blocks in proportion to their energy.
        assert_eq!(&e[..5], &[4.0, 4.0, 8.0, 0.0, 2.0]);
        // The frame reports its group and is not drawn hot.
        assert_eq!((e[5], r[5].util), (16.0, 0.0));
        assert_eq!(r.iter().map(|x| x.util).collect::<Vec<_>>()[..5], [0.5, 0.5, 1.0, 0.0, 0.25]);
        // Core 1 has no block here: out of the view.
        assert_eq!(view_total(&claims, &inst), 18.0);
        // A Rest block takes the unclaimed energy of its group.
        let claims = vec![p(core, &["l1d"]), Claim::Rest(core)];
        let (_, e) = distribute(&claims, &inst);
        assert_eq!(e, vec![4.0, 12.0]);
    }

    fn cpu_run(cfg: &SimConfig, src: &str) -> CpuCtr {
        let prog = simpipe_core::sim::Program::RiscvAsm(src.into());
        let st = simpipe_core::sim::Simulation::new(cfg.clone(), &prog, &[]).unwrap().run().unwrap();
        CpuCtr::from_stats(&st)
    }

    /// Streams over 256 KiB (misses to DRAM) with some arithmetic.
    pub(crate) const STREAM: &str = "  .text\n_start:\n  li s0, 4\n2: la t1, buf\n  \
        li t0, 4096\n1: ld a0, 0(t1)\n  addi a0, a0, 3\n  sd a0, 8(t1)\n  addi t1, t1, 64\n  addi t0, t0, -1\n  \
        bnez t0, 1b\n  addi s0, s0, -1\n  bnez s0, 2b\n  li a7, 93\n  li a0, 0\n  ecall\n  .data\n  .align 6\n\
        buf: .zero 266240\n";

    #[test]
    fn cpu_block_energies_sum_to_the_view_in_every_view() {
        use crate::arch::layout_cpu::{build, CpuView};
        use eframe::egui::vec2;
        use simpipe_core::config::preset;
        let mut cases = Vec::new();
        for p in ["ooo-medium", "inorder-dual", "simpipe-mt", "ooo-small"] {
            cases.push((p, 1, None));
        }
        cases.push(("ooo-medium", 4, Some("ring")));
        cases.push(("inorder-dual", 2, None));
        cases.push(("ooo-large", 4, Some("mesh")));
        for (p, cores, topo) in cases {
            let mut cfg = preset(p).unwrap();
            cfg.cores = cores;
            if let Some(t) = topo {
                cfg.mem.noc.topology = serde_json::from_value(serde_json::Value::String(t.into())).unwrap();
            }
            let w = cpu_run(&cfg, STREAM);
            let total = w.energy.total();
            assert!(total > 0.0);
            let mut views = vec![CpuView::Chip];
            views.extend((0..cores as u16).map(CpuView::Core));
            for v in views {
                let scene = build(&cfg, v, vec2(1200.0, 640.0));
                let (claims, inst) = cpu_claims(&cfg, &w, &scene);
                let (r, e) = distribute(&claims, &inst);
                let what = format!("{p} x{cores} {topo:?} {v:?}");
                let drawn: f64 =
                    e.iter().zip(&claims).filter(|(_, c)| !matches!(c, Claim::Frame(_))).map(|(x, _)| x).sum();
                let want = view_total(&claims, &inst);
                assert!((drawn - want).abs() <= 1e-9 * want.max(1e-12), "{what}: blocks {drawn} of {want}");
                if cores == 1 || v == CpuView::Chip {
                    // The whole machine is on show: every component, once.
                    assert!((want - total).abs() <= 1e-9 * total, "{what}: view {want} of {total}");
                }
                assert!(r.iter().all(|x| (0.0..=1.0).contains(&x.util)), "{what}");
                // Frames carry no power of their own.
                for (b, x) in scene.blocks.iter().zip(&r) {
                    if b.frame {
                        assert_eq!(x.util, 0.0, "{what}: frame {}", b.name);
                    }
                }
                // Sliced L3 and DRAM energy reach their blocks.
                for (b, x) in scene.blocks.iter().zip(&e) {
                    if matches!(b.probe, Probe::Cache(_, 3) | Probe::L3Slice(_) | Probe::Dram | Probe::DramChannel(_)) {
                        assert!(*x > 0.0, "{what}: {} has no energy", b.name);
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_block_energies_sum_to_the_view() {
        use crate::arch::layout_gpu::{build, GpuView};
        use eframe::egui::vec2;
        for (p, slices) in [("research-medium", 1), ("research-medium", 8), ("edu-small", 1)] {
            let mut cfg = simpipe_core::gpu::preset(p).unwrap();
            if slices > 1 {
                cfg.l2_slices = slices;
                cfg.l2.ports = cfg.l2.ports.max(slices);
                cfg.l2.mshrs = cfg.l2.mshrs.max(slices);
                cfg.xbar.port_bytes = 32;
                cfg.xbar.latency = 4;
            }
            let st = crate::arch::metrics::tests::matmul_matrix(&cfg);
            let w = GpuCtr::from_stats(&st);
            let total = w.energy.total();
            for v in [GpuView::Device, GpuView::Cu(0), GpuView::Cu(1)] {
                let scene = build(&cfg, v, vec2(1200.0, 640.0));
                let (claims, inst) = gpu_claims(&cfg, &w, &scene);
                let (_, e) = distribute(&claims, &inst);
                let what = format!("{p} slices {slices} {v:?}");
                let drawn: f64 =
                    e.iter().zip(&claims).filter(|(_, c)| !matches!(c, Claim::Frame(_))).map(|(x, _)| x).sum();
                let want = view_total(&claims, &inst);
                assert!((drawn - want).abs() <= 1e-9 * want, "{what}: blocks {drawn} of {want}");
                if v == GpuView::Device {
                    assert!((want - total).abs() <= 1e-9 * total, "{what}: view {want} of {total}");
                }
                for (b, x) in scene.blocks.iter().zip(&e) {
                    let used = |i: u16| w.cus[i as usize].pipes[3].iter().sum::<u64>() > 0;
                    let priced = match b.probe {
                        Probe::Pipe(i, 3, _) | Probe::PipeKind(i, 3) => used(i),
                        Probe::L2 | Probe::L2Slice(_) | Probe::DramChannel(_) => true,
                        Probe::Xbar => slices > 1,
                        _ => false,
                    };
                    if priced {
                        assert!(*x > 0.0, "{what}: {} has no energy", b.name);
                    }
                }
            }
        }
    }
}
