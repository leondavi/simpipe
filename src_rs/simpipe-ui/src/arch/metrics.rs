//! Utilization of every probed component, from cumulative counters.
//!
//! Counters are copied out of each statistics snapshot. The heat of the
//! "live" view is the difference between the newest snapshot and one taken
//! a moment earlier (an interval rate); the "whole run" view uses the
//! cumulative counters. Every utilization is a fraction in [0, 1]:
//! occupancies over capacity, busy unit-cycles over unit-cycles, events over
//! the slots available for them.

use simpipe_core::bpred::BpredStats;
use simpipe_core::config::{CoreModel, SimConfig};
use simpipe_core::gpu::{ExecModel, GpuConfig, LaunchStats};
use simpipe_core::mem::dram::DramStats;
use simpipe_core::mem::noc::NocStats;
use simpipe_core::stats::{CoreActivity, SimStats};
use simpipe_core::types::Isa;

use super::model::Probe;

/// `n / d` clamped to [0, 1]; 0 when there is nothing to divide by.
pub fn ratio(n: f64, d: f64) -> f32 {
    if d <= 0.0 || !d.is_finite() || !n.is_finite() {
        0.0
    } else {
        (n / d).clamp(0.0, 1.0) as f32
    }
}

fn sub(a: u64, b: u64) -> u64 {
    a.saturating_sub(b)
}

fn subv(a: &[u64], b: &[u64]) -> Vec<u64> {
    a.iter().enumerate().map(|(i, &x)| sub(x, b.get(i).copied().unwrap_or(0))).collect()
}

/// Share of cycles in which at least `lane + 1` events happened.
pub fn lane_share(hist: &[u64], lane: usize, cycles: u64) -> f32 {
    let n: u64 = hist.iter().skip(lane + 1).sum();
    ratio(n as f64, cycles as f64)
}

fn pct(u: f32) -> String {
    format!("{:.1}%", u * 100.0)
}

fn num(v: u64) -> String {
    crate::widgets::fmt_sep(v)
}

fn rate(n: u64, cycles: u64) -> String {
    format!("{:.3} / cycle", if cycles > 0 { n as f64 / cycles as f64 } else { 0.0 })
}

// ======================================================================= CPU

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoreCtr {
    pub cycles: u64,
    pub insts: u64,
    pub uops: u64,
    pub loads: u64,
    pub stores: u64,
    pub act: CoreActivity,
    pub bp: BpredStats,
    pub thread_insts: Vec<u64>,
    /// Micro-ops of each hardware thread (in-order: counted at issue).
    pub thread_uops: Vec<u64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CacheCtr {
    pub accesses: u64,
    pub misses: u64,
    pub writebacks: u64,
    /// Requests sent to the next level: misses that allocate an MSHR (not
    /// merged ones, nor write-backs from above that allocate without a
    /// fetch), upper-level prefetch requests that missed, this cache's own
    /// prefetches and its write-backs.
    pub down: u64,
    pub mshr_busy: u64,
}

impl CacheCtr {
    fn of(s: &simpipe_core::mem::CacheStats) -> Self {
        CacheCtr {
            accesses: s.accesses + s.prefetch_requests,
            misses: s.misses,
            writebacks: s.writebacks,
            down: s.misses.saturating_sub(s.mshr_merges + s.writeback_misses)
                + s.prefetch_request_misses
                + s.prefetches
                + s.writebacks,
            mshr_busy: s.mshr_busy_cycles,
        }
    }

    fn since(&self, p: &CacheCtr) -> CacheCtr {
        CacheCtr {
            accesses: sub(self.accesses, p.accesses),
            misses: sub(self.misses, p.misses),
            writebacks: sub(self.writebacks, p.writebacks),
            down: sub(self.down, p.down),
            mshr_busy: sub(self.mshr_busy, p.mshr_busy),
        }
    }

    fn add(&mut self, o: &CacheCtr) {
        self.accesses += o.accesses;
        self.misses += o.misses;
        self.writebacks += o.writebacks;
        self.down += o.down;
        self.mshr_busy += o.mshr_busy;
    }
}

/// Interconnect counters of a CPU snapshot or interval.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NocCtr {
    pub topology: String,
    pub messages: u64,
    pub hops: u64,
    pub contention: u64,
    /// Flits carried by each link (one flit per link per cycle at most).
    pub link_flits: Vec<u64>,
}

impl NocCtr {
    fn of(n: &NocStats) -> Self {
        NocCtr {
            topology: n.topology.clone(),
            messages: n.messages,
            hops: n.hops,
            contention: n.contention_cycles,
            link_flits: n.link_flits.clone(),
        }
    }

    fn since(&self, p: &NocCtr) -> NocCtr {
        NocCtr {
            topology: self.topology.clone(),
            messages: sub(self.messages, p.messages),
            hops: sub(self.hops, p.hops),
            contention: sub(self.contention, p.contention),
            link_flits: subv(&self.link_flits, &p.link_flits),
        }
    }
}

/// DRAM counters: the data-bus busy cycles of every channel that have
/// elapsed by the snapshot (the simulator books a transfer when it is
/// scheduled, possibly ahead of the simulated time; the part booked ahead
/// is left out), and the reads and writes of every channel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DramCtr {
    pub busy: u64,
    pub bytes: u64,
    pub reads: u64,
    pub writes: u64,
    pub ch_busy: Vec<u64>,
    pub ch_reads: Vec<u64>,
    pub ch_writes: Vec<u64>,
}

impl DramCtr {
    pub fn of(d: &DramStats) -> Self {
        let ch_busy: Vec<u64> = d
            .channel_busy_cycles
            .iter()
            .enumerate()
            .map(|(i, &b)| b.saturating_sub(d.channel_busy_ahead.get(i).copied().unwrap_or(0)))
            .collect();
        DramCtr {
            // Statistics without per-channel counters (older files) only
            // have the booked total.
            busy: if ch_busy.is_empty() { d.bus_busy_cycles } else { ch_busy.iter().sum() },
            bytes: d.bytes,
            reads: d.reads,
            writes: d.writes,
            ch_busy,
            ch_reads: d.channel_reads.clone(),
            ch_writes: d.channel_writes.clone(),
        }
    }

    fn since(&self, p: &DramCtr) -> DramCtr {
        DramCtr {
            busy: sub(self.busy, p.busy),
            bytes: sub(self.bytes, p.bytes),
            reads: sub(self.reads, p.reads),
            writes: sub(self.writes, p.writes),
            ch_busy: subv(&self.ch_busy, &p.ch_busy),
            ch_reads: subv(&self.ch_reads, &p.ch_reads),
            ch_writes: subv(&self.ch_writes, &p.ch_writes),
        }
    }
}

/// Counters of a CPU snapshot (cumulative) or of an interval (a difference).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuCtr {
    pub cycles: u64,
    /// Cumulative energy by component (Power colour mode).
    pub energy: super::power::EnergyCtr,
    pub cores: Vec<CoreCtr>,
    pub caches: Vec<(String, CacheCtr)>,
    pub dram: DramCtr,
    pub noc: Option<NocCtr>,
    /// Architectural (integer, FP, vector) registers of the program's ISA,
    /// reserved out of the physical register files.
    pub arch_regs: (u32, u32, u32),
}

impl CpuCtr {
    pub fn from_stats(st: &SimStats) -> Self {
        CpuCtr {
            cycles: st.cycles,
            energy: super::power::EnergyCtr::from_report(&st.energy),
            cores: st
                .cores
                .iter()
                .map(|c| CoreCtr {
                    cycles: c.cycles,
                    insts: c.insts,
                    uops: c.uops,
                    loads: c.loads,
                    stores: c.stores,
                    act: c.activity.clone(),
                    bp: c.bpred.clone(),
                    thread_insts: c.threads.iter().map(|t| t.insts).collect(),
                    thread_uops: c.threads.iter().map(|t| t.uops).collect(),
                })
                .collect(),
            caches: st.caches.iter().map(|c| (c.name.clone(), CacheCtr::of(&c.stats))).collect(),
            dram: DramCtr::of(&st.dram),
            noc: st.noc.as_ref().map(NocCtr::of),
            arch_regs: Isa::from_name(&st.isa).unwrap_or(Isa::Riscv).arch_regs(),
        }
    }

    /// Counters of the interval from `prev` to `self`. When `prev` is not an
    /// earlier snapshot of the same run (a restart or another
    /// configuration), the cumulative counters are returned.
    pub fn since(&self, prev: &CpuCtr) -> CpuCtr {
        let same_run = prev.cycles <= self.cycles
            && prev.cores.len() == self.cores.len()
            && prev.caches.len() == self.caches.len()
            && prev.cores.iter().zip(&self.cores).all(|(p, c)| p.cycles <= c.cycles && p.uops <= c.uops);
        if !same_run {
            return self.clone();
        }
        let core = |c: &CoreCtr, p: &CoreCtr| {
            let (a, b) = (&c.act, &p.act);
            CoreCtr {
                cycles: sub(c.cycles, p.cycles),
                insts: sub(c.insts, p.insts),
                uops: sub(c.uops, p.uops),
                loads: sub(c.loads, p.loads),
                stores: sub(c.stores, p.stores),
                thread_insts: subv(&c.thread_insts, &p.thread_insts),
                thread_uops: subv(&c.thread_uops, &p.thread_uops),
                bp: BpredStats {
                    branches: sub(c.bp.branches, p.bp.branches),
                    cond_branches: sub(c.bp.cond_branches, p.bp.cond_branches),
                    cond_mispredicts: sub(c.bp.cond_mispredicts, p.bp.cond_mispredicts),
                    indirect: sub(c.bp.indirect, p.bp.indirect),
                    indirect_mispredicts: sub(c.bp.indirect_mispredicts, p.bp.indirect_mispredicts),
                    returns: sub(c.bp.returns, p.bp.returns),
                    return_mispredicts: sub(c.bp.return_mispredicts, p.bp.return_mispredicts),
                    btb_misses: sub(c.bp.btb_misses, p.bp.btb_misses),
                    decode_redirects: sub(c.bp.decode_redirects, p.bp.decode_redirects),
                    mispredicts: sub(c.bp.mispredicts, p.bp.mispredicts),
                    btb_bubbles: sub(c.bp.btb_bubbles, p.bp.btb_bubbles),
                },
                act: CoreActivity {
                    fetched: sub(a.fetched, b.fetched),
                    fetch_hist: subv(&a.fetch_hist, &b.fetch_hist),
                    renamed: sub(a.renamed, b.renamed),
                    rename_hist: subv(&a.rename_hist, &b.rename_hist),
                    issued: sub(a.issued, b.issued),
                    issue_hist: subv(&a.issue_hist, &b.issue_hist),
                    commit_hist: subv(&a.commit_hist, &b.commit_hist),
                    fetch_queue_occ: sub(a.fetch_queue_occ, b.fetch_queue_occ),
                    rob_occ: sub(a.rob_occ, b.rob_occ),
                    iq_occ: sub(a.iq_occ, b.iq_occ),
                    lq_occ: sub(a.lq_occ, b.lq_occ),
                    sq_occ: sub(a.sq_occ, b.sq_occ),
                    store_buffer_occ: sub(a.store_buffer_occ, b.store_buffer_occ),
                    int_regs_occ: sub(a.int_regs_occ, b.int_regs_occ),
                    fp_regs_occ: sub(a.fp_regs_occ, b.fp_regs_occ),
                    vec_regs_occ: sub(a.vec_regs_occ, b.vec_regs_occ),
                    fu_unit_busy: a
                        .fu_unit_busy
                        .iter()
                        .enumerate()
                        .map(|(i, u)| subv(u, b.fu_unit_busy.get(i).map(|v| v.as_slice()).unwrap_or(&[])))
                        .collect(),
                },
            }
        };
        CpuCtr {
            cycles: sub(self.cycles, prev.cycles),
            energy: self.energy.since(&prev.energy),
            cores: self.cores.iter().zip(&prev.cores).map(|(c, p)| core(c, p)).collect(),
            caches: self.caches.iter().zip(&prev.caches).map(|((n, c), (_, p))| (n.clone(), c.since(p))).collect(),
            dram: self.dram.since(&prev.dram),
            noc: match (&self.noc, &prev.noc) {
                (Some(a), Some(b)) => Some(a.since(b)),
                (a, _) => a.clone(),
            },
            arch_regs: self.arch_regs,
        }
    }
}

pub const LEVELS: [&str; 4] = ["l1i", "l1d", "l2", "l3"];

/// Utilization and details of CPU probes over a window of counters.
pub struct CpuEval<'a> {
    pub cfg: &'a SimConfig,
    pub w: &'a CpuCtr,
}

/// A probe's reading: utilization, an optional secondary indicator in
/// [0, 1] (MSHR occupancy, mispredict rate) and its meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Reading {
    pub util: f32,
    pub extra: Option<(f32, Extra)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extra {
    /// MSHR occupancy (drawn as a ring/bar).
    Mshr,
    /// Mispredict rate (full bar = 20%).
    Mispredict,
}

impl Reading {
    fn of(util: f32) -> Self {
        Reading { util, extra: None }
    }
    fn with(util: f32, x: f32, e: Extra) -> Self {
        Reading { util, extra: Some((x, e)) }
    }
}

/// Mispredict rate as a bar fraction (20% fills it).
fn mp_bar(miss: u64, of: u64) -> f32 {
    ratio(miss as f64 * 5.0, of as f64)
}

/// Statistics name of cache level `lvl` (0 l1i .. 3 l3) of a configuration.
pub fn level_name(cfg: &SimConfig, lvl: u8) -> &str {
    let m = &cfg.mem;
    let c = match lvl {
        0 => Some(&m.l1i),
        1 => Some(&m.l1d),
        2 => m.l2.as_ref(),
        _ => m.l3.as_ref(),
    };
    c.map(|c| c.name.as_str()).filter(|n| !n.is_empty()).unwrap_or(LEVELS[lvl.min(3) as usize])
}

/// Whether statistics cache `name` is (a slice of) the cache named `base`.
pub fn is_part_of(name: &str, base: &str) -> bool {
    name == base || name.strip_prefix(base).and_then(|r| r.strip_prefix('.')).is_some_and(|r| r.parse::<u32>().is_ok())
}

/// Whether the configuration's functional units execute vector operations
/// (it then has a vector register file).
pub fn has_vector_unit(fus: &[simpipe_core::config::FuPool]) -> bool {
    fus.iter().any(|p| p.ops.iter().any(|o| o.class.is_vector()))
}

impl CpuEval<'_> {
    fn ooo(&self) -> bool {
        self.cfg.model == CoreModel::Ooo
    }

    /// Architectural registers kept out of each physical file: the ISA's,
    /// once per simultaneous thread of an out-of-order core.
    fn arch_reserved(&self) -> (u32, u32, u32) {
        let (ai, af, av) = self.w.arch_regs;
        let n = if self.ooo() { self.cfg.ooo.threads.max(1) } else { 1 };
        (ai * n, af * n, av * n)
    }

    fn core(&self, k: u16) -> Option<&CoreCtr> {
        self.w.cores.get(k as usize)
    }

    fn fus(&self) -> &[simpipe_core::config::FuPool] {
        if self.ooo() {
            &self.cfg.ooo.fus
        } else {
            &self.cfg.inorder.fus
        }
    }

    fn fetch_width(&self) -> u32 {
        if self.ooo() {
            self.cfg.ooo.fetch_width
        } else {
            self.cfg.inorder.fetch_width
        }
    }

    fn issue_width(&self) -> u32 {
        if self.ooo() {
            self.cfg.ooo.issue_width
        } else {
            self.cfg.inorder.issue_width
        }
    }

    /// Branch-prediction slots per cycle (fetch blocks per cycle).
    fn bp_slots(&self) -> f64 {
        if self.ooo() {
            self.cfg.ooo.max_taken_per_cycle.max(1) as f64
        } else {
            1.0
        }
    }

    fn cache_cfg(&self, lvl: u8) -> Option<&simpipe_core::mem::CacheConfig> {
        let m = &self.cfg.mem;
        match lvl {
            0 => Some(&m.l1i),
            1 => Some(&m.l1d),
            2 => m.l2.as_ref(),
            _ => m.l3.as_ref(),
        }
    }

    /// Statistics name of a cache level of core `k` (the L3's first or only
    /// slice for level 3).
    pub fn cache_name(&self, k: u16, lvl: u8) -> String {
        let base = level_name(self.cfg, lvl);
        if self.cfg.cores > 1 && lvl < 3 {
            format!("{base}.{k}")
        } else {
            base.to_string()
        }
    }

    /// Counters of the L3's slices (one entry for a monolithic L3).
    fn l3_parts(&self) -> Vec<&CacheCtr> {
        let base = level_name(self.cfg, 3);
        self.w.caches.iter().filter(|(n, _)| is_part_of(n, base)).map(|(_, c)| c).collect()
    }

    /// Slices of the L3 in the statistics (1 when monolithic).
    pub fn l3_slices(&self) -> u32 {
        (self.l3_parts().len() as u32).max(1)
    }

    /// Ports and MSHRs of one L3 slice (the simulator divides the MSHRs
    /// among the slices; each slice has `mem.l3.ports`).
    fn l3_slice_shape(&self) -> (u32, u32) {
        let n = self.l3_slices();
        let c = self.cache_cfg(3);
        let ports = c.map(|c| c.ports).unwrap_or(1).max(1);
        let mshrs = c.map(|c| if n > 1 { (c.mshrs / n).max(1) } else { c.mshrs }).unwrap_or(1).max(1);
        (ports, mshrs)
    }

    /// Counters of cache level `lvl` of core `k`: the L3 sums its slices.
    fn cache(&self, k: u16, lvl: u8) -> Option<CacheCtr> {
        if lvl >= 3 {
            let parts = self.l3_parts();
            if parts.is_empty() {
                return None;
            }
            let mut sum = CacheCtr::default();
            for p in parts {
                sum.add(p);
            }
            return Some(sum);
        }
        let n = self.cache_name(k, lvl);
        self.w.caches.iter().find(|(c, _)| *c == n).map(|(_, c)| c.clone())
    }

    fn l3_slice(&self, i: u16) -> Option<&CacheCtr> {
        let n = format!("{}.{i}", level_name(self.cfg, 3));
        self.w.caches.iter().find(|(c, _)| *c == n).map(|(_, c)| c)
    }

    /// Ports and MSHRs of a cache level (all the L3's slices together).
    fn cache_shape(&self, lvl: u8) -> Option<(u32, u32)> {
        let c = self.cache_cfg(lvl)?;
        if lvl >= 3 {
            let (p, m) = self.l3_slice_shape();
            let n = self.l3_slices();
            return Some((p * n, m * n));
        }
        Some((c.ports.max(1), c.mshrs.max(1)))
    }

    /// Cycles of the window for core `k` (the chip's for shared parts).
    fn cyc(&self, k: u16) -> u64 {
        self.core(k).map(|c| c.cycles).unwrap_or(self.w.cycles)
    }

    /// Bytes per cycle of all DRAM channels.
    /// Peak DRAM bandwidth in bytes per core cycle (the DRAM timings count
    /// cycles of the DRAM clock).
    fn dram_bw(&self) -> f64 {
        let d = &self.cfg.mem.dram.at_clock(self.cfg.freq_ghz);
        d.bytes_per_cycle * d.channels.max(1) as f64
    }

    /// Where the requests of cache level `lvl` go: the next cache level's
    /// ports, or DRAM (None).
    fn next_ports(&self, lvl: u8) -> Option<u32> {
        let l3 = self.cache_shape(3).map(|s| s.0);
        match lvl {
            0 | 1 => self.cache_shape(2).map(|s| s.0).or(l3),
            2 => l3,
            _ => None,
        }
    }

    pub fn read(&self, p: Probe) -> Reading {
        let none = CoreCtr::default();
        let k = core_of(p);
        let c = self.core(k).unwrap_or(&none);
        let cy = c.cycles as f64;
        let a = &c.act;
        let o = &self.cfg.ooo;
        let io = &self.cfg.inorder;
        let (ai, af, av) = self.arch_reserved();
        match p {
            Probe::DirPred(_) => Reading::with(
                ratio(c.bp.cond_branches as f64, cy * self.bp_slots()),
                mp_bar(c.bp.cond_mispredicts, c.bp.cond_branches),
                Extra::Mispredict,
            ),
            Probe::Btb(_) | Probe::FlowBranchUpdate(_) => Reading::with(
                ratio(c.bp.branches as f64, cy * self.bp_slots()),
                mp_bar(c.bp.btb_misses, c.bp.branches),
                Extra::Mispredict,
            ),
            Probe::Ras(_) => Reading::with(
                ratio(c.bp.returns as f64, cy * self.bp_slots()),
                mp_bar(c.bp.return_mispredicts, c.bp.returns),
                Extra::Mispredict,
            ),
            Probe::Fetch(_) => {
                Reading::of(ratio((c.cycles - a.fetch_hist.first().copied().unwrap_or(0).min(c.cycles)) as f64, cy))
            }
            Probe::FetchQueue(_) => {
                let cap = if self.ooo() {
                    (o.fetch_buffer * o.threads.max(1)) as f64
                } else {
                    (io.threads * io.fetch_queue) as f64
                };
                Reading::of(ratio(a.fetch_queue_occ as f64, cy * cap))
            }
            Probe::DecodeLane(_, i) => Reading::of(lane_share(&a.fetch_hist, i as usize, c.cycles)),
            Probe::RenameLane(_, i) => Reading::of(lane_share(&a.rename_hist, i as usize, c.cycles)),
            Probe::IssueLane(_, i) => Reading::of(lane_share(&a.issue_hist, i as usize, c.cycles)),
            Probe::Rob(_) => Reading::of(ratio(a.rob_occ as f64, cy * o.rob_size as f64)),
            Probe::Iq(_) => Reading::of(ratio(a.iq_occ as f64, cy * o.iq_size as f64)),
            Probe::Lq(_) => Reading::of(ratio(a.lq_occ as f64, cy * o.lq_size as f64)),
            Probe::Sq(_) => Reading::of(ratio(a.sq_occ as f64, cy * o.sq_size as f64)),
            Probe::StoreBuffer(_) => {
                let cap = if self.ooo() { o.store_buffer } else { io.store_buffer };
                Reading::of(ratio(a.store_buffer_occ as f64, cy * cap.max(1) as f64))
            }
            Probe::IntRegs(_) => Reading::of(ratio(a.int_regs_occ as f64, cy * rename_pool(o.int_phys_regs, ai))),
            Probe::FpRegs(_) => Reading::of(ratio(a.fp_regs_occ as f64, cy * rename_pool(o.fp_phys_regs, af))),
            Probe::VecRegs(_) => Reading::of(ratio(a.vec_regs_occ as f64, cy * rename_pool(o.vec_regs(), av))),
            Probe::Port(_, pool, u) => {
                let b = a.fu_unit_busy.get(pool as usize).and_then(|v| v.get(u as usize)).copied().unwrap_or(0);
                Reading::of(ratio(b as f64, cy))
            }
            Probe::Commit(_) | Probe::FlowCommit(_) => {
                let w = if self.ooo() { o.commit_width } else { io.issue_width };
                Reading::of(ratio(c.uops as f64, cy * w as f64))
            }
            Probe::ExecStage(_, _) | Probe::Core(_) | Probe::FlowIssue(_) => {
                Reading::of(ratio(a.issued as f64, cy * self.issue_width() as f64))
            }
            Probe::Thread(_, t) => {
                let n = c.thread_uops.get(t as usize).copied().unwrap_or(0);
                Reading::of(ratio(n as f64, cy * self.issue_width() as f64))
            }
            Probe::FlowFetch(_) => Reading::of(ratio(a.fetched as f64, cy * self.fetch_width() as f64)),
            Probe::FlowRename(_) => Reading::of(ratio(a.renamed as f64, cy * o.rename_width as f64)),
            Probe::FlowLoads(_) | Probe::FlowStores(_) => {
                let (n, pool) = if matches!(p, Probe::FlowLoads(_)) { (c.loads, "load") } else { (c.stores, "store") };
                let units = self.fus().iter().find(|f| f.name == pool).map(|f| f.count).unwrap_or(1).max(1);
                Reading::of(ratio(n as f64, cy * units as f64))
            }
            Probe::Cache(_, lvl) => {
                let Some((ports, mshrs)) = self.cache_shape(lvl) else { return Reading::default() };
                let cyc = if lvl == 3 { self.w.cycles } else { c.cycles } as f64;
                match self.cache(k, lvl) {
                    Some(s) => Reading::with(
                        ratio(s.accesses as f64, cyc * ports as f64),
                        ratio(s.mshr_busy as f64, cyc * mshrs as f64),
                        Extra::Mshr,
                    ),
                    None => Reading::default(),
                }
            }
            Probe::L3Slice(i) => {
                let (ports, mshrs) = self.l3_slice_shape();
                let cyc = self.w.cycles as f64;
                match self.l3_slice(i) {
                    Some(s) => Reading::with(
                        ratio(s.accesses as f64, cyc * ports as f64),
                        ratio(s.mshr_busy as f64, cyc * mshrs as f64),
                        Extra::Mshr,
                    ),
                    None => Reading::default(),
                }
            }
            Probe::FlowMiss(_, lvl) => {
                // Requests of `lvl` over the next level's ports, or over the
                // DRAM's bandwidth (a line each).
                let Some(s) = self.cache(k, lvl) else { return Reading::default() };
                let cyc = if lvl == 3 { self.w.cycles } else { self.cyc(k) } as f64;
                match self.next_ports(lvl) {
                    Some(np) => Reading::of(ratio(s.down as f64, cyc * np as f64)),
                    None => {
                        let line = self.cache_cfg(lvl).map(|c| c.line_bytes).unwrap_or(64) as f64;
                        Reading::of(ratio(s.down as f64 * line, cyc * self.dram_bw()))
                    }
                }
            }
            Probe::Noc => match &self.w.noc {
                Some(n) => {
                    let flits: u64 = n.link_flits.iter().sum();
                    Reading::of(ratio(flits as f64, self.w.cycles as f64 * n.link_flits.len() as f64))
                }
                None => Reading::default(),
            },
            Probe::Dram => Reading::of(ratio(
                self.w.dram.busy as f64,
                self.w.cycles as f64 * self.cfg.mem.dram.channels.max(1) as f64,
            )),
            Probe::DramChannel(i) => match self.w.dram.ch_busy.get(i as usize) {
                Some(&b) => Reading::of(ratio(b as f64, self.w.cycles as f64)),
                // Older statistics: the channels' average.
                None => self.read(Probe::Dram),
            },
            _ => Reading::default(),
        }
    }

    /// Exact numbers behind a probe, for tooltips and the detail card.
    pub fn detail(&self, p: Probe) -> Vec<(String, String)> {
        let r = self.read(p);
        let mut v: Vec<(String, String)> = vec![("Utilization".into(), pct(r.util))];
        let none = CoreCtr::default();
        let k = core_of(p);
        let c = self.core(k).unwrap_or(&none);
        let cy = c.cycles;
        let a = &c.act;
        let o = &self.cfg.ooo;
        let (ai, af, av) = self.arch_reserved();
        let mut row = |l: &str, s: String| v.push((l.to_string(), s));
        match p {
            Probe::DirPred(_) => {
                row("Conditional branches", num(c.bp.cond_branches));
                row("Mispredicted", num(c.bp.cond_mispredicts));
                row("Rate", rate(c.bp.cond_branches, cy));
                row("Definition", "predictions / (cycles x fetch blocks per cycle)".into());
            }
            Probe::Btb(_) | Probe::FlowBranchUpdate(_) => {
                row("Branches", num(c.bp.branches));
                row("BTB misses", num(c.bp.btb_misses));
                row("Mispredicts (all)", num(c.bp.mispredicts));
                row("Definition", "lookups / (cycles x fetch blocks per cycle)".into());
            }
            Probe::Ras(_) => {
                row("Returns", num(c.bp.returns));
                row("Mispredicted", num(c.bp.return_mispredicts));
                row("Entries", self.cfg.bpred.ras_entries.to_string());
                row("Definition", "returns / (cycles x fetch blocks per cycle)".into());
            }
            Probe::Fetch(_) | Probe::FlowFetch(_) => {
                row("Micro-ops fetched", num(a.fetched));
                row("Rate", rate(a.fetched, cy));
                row("Fetch width", self.fetch_width().to_string());
                row(
                    "Definition",
                    if matches!(p, Probe::Fetch(_)) {
                        "cycles fetching / cycles"
                    } else {
                        "fetched / (cycles x width)"
                    }
                    .into(),
                );
            }
            Probe::FetchQueue(_) => {
                row("Mean entries", format!("{:.1}", a.fetch_queue_occ as f64 / cy.max(1) as f64));
                row("Definition", "mean occupancy / capacity".into());
            }
            Probe::DecodeLane(_, i) | Probe::RenameLane(_, i) | Probe::IssueLane(_, i) => {
                row("Lane", (i + 1).to_string());
                row("Definition", format!("cycles with at least {} micro-ops / cycles", i + 1));
            }
            Probe::Rob(_) | Probe::Iq(_) | Probe::Lq(_) | Probe::Sq(_) | Probe::StoreBuffer(_) => {
                let (occ, cap) = match p {
                    Probe::Rob(_) => (a.rob_occ, o.rob_size),
                    Probe::Iq(_) => (a.iq_occ, o.iq_size),
                    Probe::Lq(_) => (a.lq_occ, o.lq_size),
                    Probe::Sq(_) => (a.sq_occ, o.sq_size),
                    _ => (a.store_buffer_occ, if self.ooo() { o.store_buffer } else { self.cfg.inorder.store_buffer }),
                };
                row("Mean entries", format!("{:.1} of {cap}", occ as f64 / cy.max(1) as f64));
                row("Definition", "mean occupancy / capacity".into());
            }
            Probe::IntRegs(_) | Probe::FpRegs(_) | Probe::VecRegs(_) => {
                let (occ, cap, arch) = match p {
                    Probe::IntRegs(_) => (a.int_regs_occ, o.int_phys_regs, ai),
                    Probe::FpRegs(_) => (a.fp_regs_occ, o.fp_phys_regs, af),
                    _ => (a.vec_regs_occ, o.vec_regs(), av),
                };
                row("Mean renamed registers", format!("{:.1}", occ as f64 / cy.max(1) as f64));
                row(
                    "Physical registers",
                    format!("{cap} ({arch} architectural, {} to rename)", cap.saturating_sub(arch)),
                );
                row("Definition", "mean renamed registers in use / registers to rename".into());
            }
            Probe::Port(_, pool, u) => {
                let b = a.fu_unit_busy.get(pool as usize).and_then(|v| v.get(u as usize)).copied().unwrap_or(0);
                if let Some(f) = self.fus().get(pool as usize) {
                    row("Pool", format!("{} (unit {} of {})", f.name, u + 1, f.count));
                    let ops: Vec<&str> = f.ops.iter().map(|o| o.class.name()).collect();
                    row("Operations", ops.join(", "));
                }
                row("Busy cycles", format!("{} of {}", num(b), num(cy)));
                row("Definition", "busy cycles / cycles".into());
            }
            Probe::Commit(_) | Probe::FlowCommit(_) => {
                row("Micro-ops committed", num(c.uops));
                row("Instructions", num(c.insts));
                row("Rate", rate(c.uops, cy));
                row("Definition", "committed / (cycles x commit width)".into());
            }
            Probe::FlowRename(_) => {
                row("Micro-ops renamed", num(a.renamed));
                row("Rate", rate(a.renamed, cy));
            }
            Probe::ExecStage(_, _) => {
                row("Micro-ops issued", num(a.issued));
                row("Rate", rate(a.issued, cy));
                row(
                    "Definition",
                    "issued / (cycles x issue width): every micro-op passes each stage in turn, so the stages read alike"
                        .into(),
                );
            }
            Probe::Core(_) | Probe::FlowIssue(_) => {
                row("Micro-ops issued", num(a.issued));
                row("Rate", rate(a.issued, cy));
                row("IPC", format!("{:.3}", c.insts as f64 / cy.max(1) as f64));
                row("Definition", "issued / (cycles x issue width)".into());
            }
            Probe::Thread(_, t) => {
                row("Micro-ops issued", num(c.thread_uops.get(t as usize).copied().unwrap_or(0)));
                row("Instructions", num(c.thread_insts.get(t as usize).copied().unwrap_or(0)));
                let what = if self.ooo() { "committed" } else { "issued" };
                row("Definition", format!("the thread's {what} micro-ops / (cycles x issue width)"));
            }
            Probe::FlowLoads(_) => {
                row("Loads", num(c.loads));
                row("Rate", rate(c.loads, cy));
            }
            Probe::FlowStores(_) => {
                row("Stores", num(c.stores));
                row("Rate", rate(c.stores, cy));
            }
            Probe::Cache(_, lvl) | Probe::FlowMiss(_, lvl) => {
                if let (Some(s), Some((ports, mshrs))) = (self.cache(k, lvl), self.cache_shape(lvl)) {
                    let cyc = if lvl == 3 { self.w.cycles } else { cy };
                    row("Accesses", num(s.accesses));
                    row(
                        "Misses",
                        format!("{} ({:.1}%)", num(s.misses), ratio(s.misses as f64, s.accesses as f64) * 100.0),
                    );
                    row("Requests to the next level", num(s.down));
                    let n = self.l3_slices();
                    if lvl >= 3 && n > 1 {
                        row("Slices", format!("{n}, {} ports and {} MSHRs each", ports / n, mshrs / n));
                    } else {
                        row("Ports / MSHRs", format!("{ports} / {mshrs}"));
                    }
                    row("MSHR occupancy", pct(ratio(s.mshr_busy as f64, cyc as f64 * mshrs as f64)));
                    if matches!(p, Probe::FlowMiss(..)) {
                        let to = if self.next_ports(lvl).is_some() {
                            "the next level's ports"
                        } else {
                            "DRAM bandwidth (a line each)"
                        };
                        row("Definition", format!("requests to the next level / {to}"));
                    } else {
                        row("Definition", "accesses / (cycles x ports)".into());
                    }
                }
            }
            Probe::L3Slice(i) => {
                if let Some(s) = self.l3_slice(i) {
                    let (ports, mshrs) = self.l3_slice_shape();
                    row("Accesses", num(s.accesses));
                    row(
                        "Misses",
                        format!("{} ({:.1}%)", num(s.misses), ratio(s.misses as f64, s.accesses as f64) * 100.0),
                    );
                    row("Ports / MSHRs", format!("{ports} / {mshrs}"));
                    row("MSHR occupancy", pct(ratio(s.mshr_busy as f64, self.w.cycles as f64 * mshrs as f64)));
                    row("Definition", "accesses / (cycles x the slice's ports)".into());
                }
            }
            Probe::Noc => {
                if let Some(n) = &self.w.noc {
                    let cfg = &self.cfg.mem.noc;
                    row(
                        "Topology",
                        format!("{}, {} links of {} B/cycle", n.topology, n.link_flits.len(), cfg.link_bytes),
                    );
                    row("Messages", num(n.messages));
                    row("Mean hops", format!("{:.2}", n.hops as f64 / n.messages.max(1) as f64));
                    row("Contention cycles", num(n.contention));
                    let busiest = n.link_flits.iter().copied().max().unwrap_or(0);
                    row("Busiest link", pct(ratio(busiest as f64, self.w.cycles as f64)));
                    row("Definition", "flits / (cycles x links): a link carries one flit per cycle".into());
                }
            }
            Probe::Dram | Probe::DramChannel(_) => {
                // Bandwidth in bytes per core cycle.
                let d = &self.cfg.mem.dram.at_clock(self.cfg.freq_ghz);
                let w = &self.w.dram;
                match p {
                    Probe::DramChannel(i) if !w.ch_busy.is_empty() => {
                        let g = |v: &[u64]| v.get(i as usize).copied().unwrap_or(0);
                        row("Reads / writes", format!("{} / {}", num(g(&w.ch_reads)), num(g(&w.ch_writes))));
                        row("Busy cycles", num(g(&w.ch_busy)));
                        row("Bandwidth", format!("{:.0} B/cycle", d.bytes_per_cycle));
                        row("Definition", "the channel's data-bus busy cycles / cycles".into());
                    }
                    _ => {
                        row("Reads / writes", format!("{} / {}", num(w.reads), num(w.writes)));
                        row("Bytes", num(w.bytes));
                        row("Channels", d.channels.to_string());
                        let bw = w.bytes as f64 / self.w.cycles.max(1) as f64;
                        row("Bandwidth", format!("{bw:.2} B/cycle of {:.0}", self.dram_bw()));
                        row("Definition", "data-bus busy cycles / (cycles x channels)".into());
                    }
                }
            }
            _ => {}
        }
        v
    }
}

/// Physical registers available for renaming.
fn rename_pool(phys: u32, arch: u32) -> f64 {
    phys.saturating_sub(arch).max(1) as f64
}

/// Core index of a CPU probe (0 for shared parts).
pub fn core_of(p: Probe) -> u16 {
    match p {
        Probe::DirPred(k)
        | Probe::Btb(k)
        | Probe::Ras(k)
        | Probe::Fetch(k)
        | Probe::FetchQueue(k)
        | Probe::DecodeLane(k, _)
        | Probe::RenameLane(k, _)
        | Probe::Rob(k)
        | Probe::Iq(k)
        | Probe::Lq(k)
        | Probe::Sq(k)
        | Probe::StoreBuffer(k)
        | Probe::IntRegs(k)
        | Probe::FpRegs(k)
        | Probe::VecRegs(k)
        | Probe::Port(k, _, _)
        | Probe::Commit(k)
        | Probe::IssueLane(k, _)
        | Probe::ExecStage(k, _)
        | Probe::Thread(k, _)
        | Probe::Cache(k, _)
        | Probe::Core(k)
        | Probe::FlowFetch(k)
        | Probe::FlowRename(k)
        | Probe::FlowIssue(k)
        | Probe::FlowCommit(k)
        | Probe::FlowLoads(k)
        | Probe::FlowStores(k)
        | Probe::FlowBranchUpdate(k)
        | Probe::FlowMiss(k, _) => k,
        _ => 0,
    }
}

// ======================================================================= GPU

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CuCtr {
    /// Per scheduler (or MIMD core): issued slots, all slots, barrier slots.
    pub issued: Vec<u64>,
    pub slots: Vec<u64>,
    pub barrier: Vec<u64>,
    /// Busy cycles of every unit of each pipeline kind (ALU, SFU, LD/ST,
    /// matrix).
    pub pipes: [Vec<u64>; 4],
    pub smem: u64,
    /// Global memory sector requests, and those sent on to the L2.
    pub requests: u64,
    pub l2_requests: u64,
    pub l1_accesses: u64,
    pub l1_misses: u64,
    pub l1_mshr: u64,
    pub sg_insts: u64,
    /// Mean resident SGs (threads under MIMD) over the window.
    pub active: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuCtr {
    pub cycles: u64,
    /// Cumulative energy by component (Power colour mode).
    pub energy: super::power::EnergyCtr,
    pub cus: Vec<CuCtr>,
    pub l2_accesses: u64,
    pub l2_misses: u64,
    pub l2_mshr: u64,
    pub dram: DramCtr,
    /// Per L2 slice (sliced L2 only): accesses, misses, port-stall cycles.
    pub slices: Vec<[u64; 3]>,
    /// Crossbar: bytes moved (requests and responses), contention cycles,
    /// and the bytes through each slice's ports.
    pub xbar_bytes: u64,
    pub xbar_wait: u64,
    pub xbar_slice_bytes: Vec<u64>,
    /// Bytes each CU sent into the crossbar and received from it.
    pub xbar_cu_bytes: Vec<u64>,
}

impl GpuCtr {
    pub fn from_stats(st: &LaunchStats) -> Self {
        let n = st.sm_activity.len().max(st.sm_warp_insts.len());
        let per = st.issue_units_per_sm.max(1) as usize;
        let cus = (0..n)
            .map(|i| {
                let a = st.sm_activity.get(i).cloned().unwrap_or_default();
                let sched = st.scheduler_stalls.get(i * per..(i + 1) * per).unwrap_or(&[]);
                CuCtr {
                    issued: sched.iter().map(|s| s.issued).collect(),
                    slots: sched.iter().map(|s| s.total()).collect(),
                    barrier: sched.iter().map(|s| s.barrier).collect(),
                    pipes: [a.alu_busy, a.sfu_busy, a.ldst_busy, a.matrix_busy],
                    smem: a.smem_busy,
                    requests: a.mem_requests,
                    l2_requests: a.l2_requests,
                    l1_accesses: a.l1_accesses,
                    l1_misses: a.l1_misses,
                    l1_mshr: a.l1_mshr_busy,
                    sg_insts: st.sm_warp_insts.get(i).copied().unwrap_or(0),
                    active: 0.0,
                }
            })
            .collect();
        GpuCtr {
            cycles: st.cycles,
            energy: super::power::EnergyCtr::from_report(&st.energy),
            cus,
            l2_accesses: st.l2.accesses + st.l2.prefetch_requests,
            l2_misses: st.l2.misses,
            l2_mshr: st.l2.mshr_busy_cycles,
            dram: DramCtr::of(&st.dram),
            slices: st.l2_slices.iter().map(|s| [s.accesses, s.misses, s.port_stall_cycles]).collect(),
            xbar_bytes: st.xbar.request_bytes + st.xbar.response_bytes,
            xbar_wait: st.xbar.contention_cycles,
            xbar_slice_bytes: st.xbar.slice_in_bytes.iter().zip(&st.xbar.slice_out_bytes).map(|(a, b)| a + b).collect(),
            xbar_cu_bytes: st
                .xbar
                .requester_out_bytes
                .iter()
                .zip(&st.xbar.requester_in_bytes)
                .map(|(a, b)| (*a).max(*b))
                .collect(),
        }
    }

    /// Interval counters from `prev` to `self` (cumulative when `prev` is
    /// not an earlier snapshot of the same launch).
    pub fn since(&self, prev: &GpuCtr) -> GpuCtr {
        if prev.cycles > self.cycles || prev.cus.len() != self.cus.len() {
            return self.clone();
        }
        GpuCtr {
            cycles: sub(self.cycles, prev.cycles),
            energy: self.energy.since(&prev.energy),
            cus: self
                .cus
                .iter()
                .zip(&prev.cus)
                .map(|(c, p)| CuCtr {
                    issued: subv(&c.issued, &p.issued),
                    slots: subv(&c.slots, &p.slots),
                    barrier: subv(&c.barrier, &p.barrier),
                    pipes: std::array::from_fn(|k| subv(&c.pipes[k], &p.pipes[k])),
                    smem: sub(c.smem, p.smem),
                    requests: sub(c.requests, p.requests),
                    l2_requests: sub(c.l2_requests, p.l2_requests),
                    l1_accesses: sub(c.l1_accesses, p.l1_accesses),
                    l1_misses: sub(c.l1_misses, p.l1_misses),
                    l1_mshr: sub(c.l1_mshr, p.l1_mshr),
                    sg_insts: sub(c.sg_insts, p.sg_insts),
                    active: c.active,
                })
                .collect(),
            l2_accesses: sub(self.l2_accesses, prev.l2_accesses),
            l2_misses: sub(self.l2_misses, prev.l2_misses),
            l2_mshr: sub(self.l2_mshr, prev.l2_mshr),
            dram: self.dram.since(&prev.dram),
            slices: if self.slices.len() == prev.slices.len() {
                self.slices.iter().zip(&prev.slices).map(|(a, b)| std::array::from_fn(|k| sub(a[k], b[k]))).collect()
            } else {
                self.slices.clone()
            },
            xbar_bytes: sub(self.xbar_bytes, prev.xbar_bytes),
            xbar_wait: sub(self.xbar_wait, prev.xbar_wait),
            xbar_slice_bytes: if self.xbar_slice_bytes.len() == prev.xbar_slice_bytes.len() {
                subv(&self.xbar_slice_bytes, &prev.xbar_slice_bytes)
            } else {
                self.xbar_slice_bytes.clone()
            },
            xbar_cu_bytes: subv(&self.xbar_cu_bytes, &prev.xbar_cu_bytes),
        }
    }

    /// Fill `active` with the mean resident SGs per CU over timeline windows
    /// ending in `(from, to]`.
    pub fn set_occupancy(&mut self, st: &LaunchStats, from: u64, to: u64) {
        let mut sum = vec![(0.0f64, 0u32); self.cus.len()];
        for t in st.timeline.iter().filter(|t| t.cycle > from && t.cycle <= to) {
            if let Some(s) = sum.get_mut(t.sm as usize) {
                s.0 += t.active_warps;
                s.1 += 1;
            }
        }
        for (c, (s, n)) in self.cus.iter_mut().zip(sum) {
            c.active = if n > 0 { s / n as f64 } else { 0.0 };
        }
    }
}

pub struct GpuEval<'a> {
    pub cfg: &'a GpuConfig,
    pub w: &'a GpuCtr,
}

pub const PIPE_NAMES: [&str; 4] = ["ALU", "SFU", "LD/ST", "Matrix"];

/// Bytes the LD/ST unit coalesces into one request per cycle (a 128-byte
/// segment: up to `128 / sector_bytes` sector requests).
const SEGMENT_BYTES: u32 = 128;

impl GpuEval<'_> {
    pub fn mimd(&self) -> bool {
        self.cfg.exec_model == ExecModel::Mimd
    }

    /// Thread contexts resident at most per CU, in the units of `active`
    /// (SGs, or threads under MIMD).
    fn slot_capacity(&self) -> f64 {
        if self.mimd() {
            let (c, t) = self.cfg.mimd_shape();
            (c * t) as f64
        } else {
            self.cfg.max_warps_per_sm as f64
        }
    }

    fn cu(&self, i: u16) -> Option<&CuCtr> {
        self.w.cus.get(i as usize)
    }

    /// Ports of L2 slice `i` (`l2.ports` is a total over the slices).
    fn slice_ports(&self, i: u16) -> f64 {
        let n = self.cfg.l2_slices.max(1);
        (self.cfg.l2.ports / n + u32::from((i as u32) < self.cfg.l2.ports % n)).max(1) as f64
    }

    /// Sector requests the LD/ST units of CU `i` can send per cycle: each
    /// unit sends one 128-byte segment per cycle.
    fn cu_mem_slots(&self, i: u16) -> f64 {
        let units = self.cu(i).map(|c| c.pipes[2].len()).unwrap_or(0).max(self.cfg.ldst.units as usize).max(1);
        let per = (SEGMENT_BYTES / self.cfg.sector_bytes.clamp(4, SEGMENT_BYTES)).max(1);
        units as f64 * per as f64
    }

    /// Traffic of the link between CUs `first..first + n` and the L2, and
    /// its capacity: bytes through the CUs' crossbar ports (the busier
    /// direction) over `port_bytes` per cycle when the crossbar limits
    /// bandwidth, else the L2-bound sector requests over what the LD/ST
    /// units can send.
    fn l2_link(&self, first: u16, n: u16) -> (f64, f64) {
        let cy = self.w.cycles as f64;
        let cus = first..first.saturating_add(n);
        let pb = self.cfg.xbar.port_bytes;
        if pb > 0 && self.w.xbar_cu_bytes.len() >= (first + n) as usize {
            let bytes: u64 = cus.map(|i| self.w.xbar_cu_bytes[i as usize]).sum();
            (bytes as f64, cy * n.max(1) as f64 * pb as f64)
        } else {
            let req: u64 = cus.clone().map(|i| self.cu(i).map_or(0, |c| c.l2_requests)).sum();
            let cap: f64 = cus.map(|i| self.cu_mem_slots(i)).sum();
            (req as f64, cy * cap)
        }
    }

    /// Bytes per cycle of one crossbar port (one 32-byte sector per cycle
    /// when the crossbar has unlimited bandwidth).
    fn xbar_port_bytes(&self) -> f64 {
        match self.cfg.xbar.port_bytes {
            0 => self.cfg.sector_bytes.max(1) as f64,
            b => b as f64,
        }
    }

    pub fn read(&self, p: Probe, regs_per_thread: u32) -> Reading {
        let none = CuCtr::default();
        let cy = self.w.cycles as f64;
        let cu_of = |i: u16| self.cu(i).unwrap_or(&none);
        match p {
            Probe::Cu(i) => {
                let c = cu_of(i);
                Reading::of(ratio(c.issued.iter().sum::<u64>() as f64, c.slots.iter().sum::<u64>() as f64))
            }
            Probe::Sched(i, s) => {
                let c = cu_of(i);
                let (n, d) = (c.issued.get(s as usize).copied(), c.slots.get(s as usize).copied());
                Reading::of(ratio(n.unwrap_or(0) as f64, d.unwrap_or(0) as f64))
            }
            Probe::Pipe(i, k, u) => {
                let b = cu_of(i).pipes[k.min(3) as usize].get(u as usize).copied().unwrap_or(0);
                Reading::of(ratio(b as f64, cy))
            }
            Probe::PipeKind(i, k) => {
                let v = &cu_of(i).pipes[k.min(3) as usize];
                Reading::of(ratio(v.iter().sum::<u64>() as f64, cy * v.len().max(1) as f64))
            }
            Probe::LocalMem(i) => Reading::of(ratio(cu_of(i).smem as f64, cy)),
            Probe::L1(i) => {
                let c = cu_of(i);
                Reading::with(
                    ratio(c.l1_accesses as f64, cy * self.cfg.l1.ports.max(1) as f64),
                    ratio(c.l1_mshr as f64, cy * self.cfg.l1.mshrs.max(1) as f64),
                    Extra::Mshr,
                )
            }
            Probe::SgSlots(i) => Reading::of(ratio(cu_of(i).active, self.slot_capacity())),
            Probe::RegFile(i) => {
                let threads = if self.mimd() { 1.0 } else { self.cfg.warp_size as f64 };
                let used = cu_of(i).active * threads * regs_per_thread as f64;
                Reading::of(ratio(used, self.cfg.regs_per_sm as f64))
            }
            Probe::Barrier(i) => {
                let c = cu_of(i);
                Reading::of(ratio(c.barrier.iter().sum::<u64>() as f64, c.slots.iter().sum::<u64>() as f64))
            }
            Probe::L2 => Reading::with(
                ratio(self.w.l2_accesses as f64, cy * self.cfg.l2.ports.max(1) as f64),
                ratio(self.w.l2_mshr as f64, cy * self.cfg.l2.mshrs.max(1) as f64),
                Extra::Mshr,
            ),
            Probe::GpuDram => Reading::of(ratio(self.w.dram.busy as f64, cy * self.cfg.dram.channels.max(1) as f64)),
            Probe::DramChannel(c) => match self.w.dram.ch_busy.get(c as usize) {
                Some(&b) => Reading::of(ratio(b as f64, cy)),
                None => self.read(Probe::GpuDram, regs_per_thread),
            },
            Probe::FlowCuMem(i) => Reading::of(ratio(cu_of(i).requests as f64, cy * self.cu_mem_slots(i))),
            Probe::FlowCuL2(i) => {
                let (n, d) = self.l2_link(i, 1);
                Reading::of(ratio(n, d))
            }
            Probe::FlowCluster(first, n) => {
                let (t, d) = self.l2_link(first, n);
                Reading::of(ratio(t, d))
            }
            Probe::L2Slice(i) => {
                let a = self.w.slices.get(i as usize).map_or(0, |s| s[0]);
                Reading::of(ratio(a as f64, cy * self.slice_ports(i)))
            }
            Probe::Xbar => {
                // Each byte crosses a requester port in one direction or the other.
                let ports = 2.0 * self.cfg.num_sms.max(1) as f64;
                Reading::of(ratio(self.w.xbar_bytes as f64, cy * ports * self.xbar_port_bytes()))
            }
            _ => Reading::default(),
        }
    }

    pub fn detail(&self, p: Probe, regs_per_thread: u32) -> Vec<(String, String)> {
        let r = self.read(p, regs_per_thread);
        let mut v: Vec<(String, String)> = vec![("Utilization".into(), pct(r.util))];
        let none = CuCtr::default();
        let cy = self.w.cycles;
        let mut row = |l: &str, s: String| v.push((l.to_string(), s));
        let unit = if self.mimd() { "core" } else { "SG scheduler" };
        match p {
            Probe::Cu(i) => {
                let c = self.cu(i).unwrap_or(&none);
                row(if self.mimd() { "Instructions" } else { "SG instructions" }, num(c.sg_insts));
                row("IPC", format!("{:.3}", c.sg_insts as f64 / cy.max(1) as f64));
                row("Definition", format!("issued slots / issue slots of every {unit}"));
            }
            Probe::Sched(i, s) => {
                let c = self.cu(i).unwrap_or(&none);
                row("Issued", num(c.issued.get(s as usize).copied().unwrap_or(0)));
                row("Barrier waits", num(c.barrier.get(s as usize).copied().unwrap_or(0)));
                row("Definition", "issued slots / issue slots".into());
            }
            Probe::Pipe(i, k, u) => {
                let c = self.cu(i).unwrap_or(&none);
                let b = c.pipes[k.min(3) as usize].get(u as usize).copied().unwrap_or(0);
                row("Unit", format!("{} {}", PIPE_NAMES[k.min(3) as usize], u + 1));
                row("Busy cycles", num(b));
                row("Definition", "busy cycles / cycles".into());
            }
            Probe::PipeKind(i, k) => {
                let c = self.cu(i).unwrap_or(&none);
                row("Units", c.pipes[k.min(3) as usize].len().to_string());
                row("Definition", "busy unit-cycles / (cycles x units)".into());
            }
            Probe::LocalMem(i) => {
                let c = self.cu(i).unwrap_or(&none);
                row("Bank-busy cycles", num(c.smem));
                row("Banks", self.cfg.shared_banks.to_string());
                row("Definition", "cycles the banks are occupied / cycles".into());
            }
            Probe::L1(i) => {
                let c = self.cu(i).unwrap_or(&none);
                row("Accesses", num(c.l1_accesses));
                row("Misses", num(c.l1_misses));
                row("MSHR occupancy", pct(r.extra.map(|e| e.0).unwrap_or(0.0)));
                row("Definition", "accesses / (cycles x ports)".into());
            }
            Probe::SgSlots(i) | Probe::RegFile(i) => {
                let c = self.cu(i).unwrap_or(&none);
                let what = if self.mimd() { "threads" } else { "SGs" };
                row(&format!("Mean resident {what}"), format!("{:.1}", c.active));
                if matches!(p, Probe::RegFile(_)) {
                    row("Registers / thread", regs_per_thread.to_string());
                    row("Definition", "registers held by resident threads / register file".into());
                } else {
                    row("Definition", format!("resident {what} / capacity"));
                }
            }
            Probe::Barrier(i) => {
                let c = self.cu(i).unwrap_or(&none);
                row("Barrier waits", num(c.barrier.iter().sum()));
                row("Definition", "issue slots waiting at a barrier / issue slots".into());
            }
            Probe::L2 => {
                row("Accesses", num(self.w.l2_accesses));
                row("Misses", num(self.w.l2_misses));
                row("MSHR occupancy", pct(r.extra.map(|e| e.0).unwrap_or(0.0)));
                row("Definition", "accesses / (cycles x ports)".into());
            }
            Probe::GpuDram => {
                row("Bytes", num(self.w.dram.bytes));
                let bw = self.w.dram.bytes as f64 / cy.max(1) as f64;
                row("Bandwidth", format!("{bw:.1} B/cycle"));
                row("Definition", "data-bus busy cycles / (cycles x channels)".into());
            }
            Probe::DramChannel(c) => {
                let d = &self.w.dram;
                let g = |v: &[u64]| v.get(c as usize).copied().unwrap_or(0);
                row("Reads / writes", format!("{} / {}", num(g(&d.ch_reads)), num(g(&d.ch_writes))));
                row("Busy cycles", num(g(&d.ch_busy)));
                row("Definition", "the channel's data-bus busy cycles / cycles".into());
            }
            Probe::FlowCuMem(i) => {
                row("Sector requests", num(self.cu(i).map(|c| c.requests).unwrap_or(0)));
                row("Definition", "sector requests / (cycles x LD/ST units x sectors per 128-byte segment)".into());
            }
            Probe::FlowCuL2(i) | Probe::FlowCluster(i, _) => {
                let n = if let Probe::FlowCluster(_, n) = p { n } else { 1 };
                let req: u64 = (i..i + n).map(|c| self.cu(c).map(|c| c.l2_requests).unwrap_or(0)).sum();
                row("Requests to the L2", num(req));
                if self.cfg.xbar.port_bytes > 0 && !self.w.xbar_cu_bytes.is_empty() {
                    let b: u64 = (i..i + n).map(|c| self.w.xbar_cu_bytes.get(c as usize).copied().unwrap_or(0)).sum();
                    row("Crossbar bytes (busier way)", num(b));
                    row("Definition", "bytes / (cycles x CU ports x port_bytes)".into());
                } else {
                    row(
                        "Definition",
                        "L1 misses, stores and atomics / (cycles x LD/ST units x sectors per 128-byte segment)".into(),
                    );
                }
            }
            Probe::L2Slice(i) => {
                let s = self.w.slices.get(i as usize).copied().unwrap_or_default();
                row("Accesses", num(s[0]));
                row("Misses", num(s[1]));
                row("Port-stall cycles", num(s[2]));
                row("Crossbar bytes", num(self.w.xbar_slice_bytes.get(i as usize).copied().unwrap_or(0)));
                row("Definition", "accesses / (cycles x the slice's ports)".into());
            }
            Probe::Xbar => {
                row("Bytes moved", num(self.w.xbar_bytes));
                row("Contention cycles", num(self.w.xbar_wait));
                let x = self.cfg.xbar;
                let bw = if x.port_bytes == 0 { "unlimited".to_string() } else { format!("{} B/cycle", x.port_bytes) };
                row("Port bandwidth", bw);
                row("Latency", format!("{} cycles", x.latency));
                let unit = if x.port_bytes == 0 { "a sector" } else { "port_bytes" };
                row("Definition", format!("bytes / (cycles x CU ports x 2 directions x {unit})"));
            }
            _ => {}
        }
        v
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use simpipe_core::config::preset;

    /// A 32 x 32 matrix product on the matrix unit
    /// (`examples/gpu/matmul_matrix_unit.simt`).
    pub(crate) fn matmul_matrix(cfg: &GpuConfig) -> LaunchStats {
        use simpipe_core::gpu::Gpu;
        let src = include_str!("../../../../examples/gpu/matmul_matrix_unit.simt");
        let k = Gpu::assemble(src).unwrap();
        let mut gpu = Gpu::new(cfg.clone()).unwrap();
        let n = 32u32;
        let one = 0x3C00_3C00u32; // two f16 ones
        let a = gpu.try_alloc((2 * n * n) as u64).unwrap();
        let b = gpu.try_alloc((2 * n * n) as u64).unwrap();
        let c = gpu.try_alloc((4 * n * n) as u64).unwrap();
        gpu.write_u32s(a, &vec![one; (n * n / 2) as usize]);
        gpu.write_u32s(b, &vec![one; (n * n / 2) as usize]);
        let st = gpu.launch(&k, [n / 16, n / 16, 1], [32, 1, 1], &[a as u32, b as u32, c as u32, n]).unwrap();
        assert!(gpu.read_u32s(c, 4).iter().all(|&w| f32::from_bits(w) == n as f32), "C = A x B");
        st
    }

    #[test]
    fn a_sliced_l3_and_the_interconnect_read_their_traffic() {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.cores = 4;
        cfg.mem.noc.topology = simpipe_core::mem::noc::Topology::Ring;
        let prog = simpipe_core::sim::Program::RiscvAsm(crate::arch::power::tests::STREAM.into());
        let st = simpipe_core::sim::Simulation::new(cfg.clone(), &prog, &[]).unwrap().run().unwrap();
        assert!(st.caches.iter().any(|c| c.name == "l3.3"), "the L3 is sliced");
        let w = CpuCtr::from_stats(&st);
        let e = CpuEval { cfg: &cfg, w: &w };
        assert_eq!(e.l3_slices(), 4);
        for p in [Probe::Cache(0, 3), Probe::L3Slice(0), Probe::L3Slice(3), Probe::FlowMiss(0, 3), Probe::Noc] {
            let u = e.read(p).util;
            assert!(u > 0.0 && u <= 1.0, "{p:?}: {u}");
        }
        // The aggregate is the slices' mean (they have equal ports).
        let mean: f32 = (0..4).map(|i| e.read(Probe::L3Slice(i)).util).sum::<f32>() / 4.0;
        assert!((e.read(Probe::Cache(1, 3)).util - mean).abs() < 1e-5);
        // Every L3 request to DRAM is a line on the bus: the L3-to-DRAM
        // wire carries what the DRAM read and wrote.
        let l3 = e.cache(0, 3).unwrap();
        let dram = st.dram.reads + st.dram.writes;
        assert!(l3.down.abs_diff(dram) * 20 <= dram, "L3 requests {} vs DRAM accesses {dram}", l3.down);
        // Each memory controller reads its own channel.
        assert_eq!(w.dram.ch_busy.len(), cfg.mem.dram.channels as usize);
        assert_eq!(w.dram.ch_reads.iter().sum::<u64>(), st.dram.reads);
    }

    #[test]
    fn rename_pools_leave_out_the_isas_architectural_registers() {
        let cfg = preset("ooo-medium").unwrap();
        let o = &cfg.ooo;
        let mut w = snapshot(1000, 0, 0);
        let free = |phys: u32, arch: u32| (phys - arch) as u64 * 1000;
        w.cores[0].act.int_regs_occ = free(o.int_phys_regs, 31);
        w.cores[0].act.fp_regs_occ = free(o.fp_phys_regs, 32);
        w.cores[0].act.vec_regs_occ = free(o.vec_regs(), 32);
        w.arch_regs = Isa::Riscv.arch_regs();
        let e = CpuEval { cfg: &cfg, w: &w };
        for p in [Probe::IntRegs(0), Probe::FpRegs(0), Probe::VecRegs(0)] {
            assert!((e.read(p).util - 1.0).abs() < 1e-6, "riscv {p:?}");
        }
        // x86: 17 integer (with RFLAGS) and 16 FP registers.
        w.arch_regs = Isa::X86.arch_regs();
        w.cores[0].act.int_regs_occ = free(o.int_phys_regs, 17);
        w.cores[0].act.fp_regs_occ = free(o.fp_phys_regs, 16);
        let e = CpuEval { cfg: &cfg, w: &w };
        assert!((e.read(Probe::IntRegs(0)).util - 1.0).abs() < 1e-6);
        assert!((e.read(Probe::FpRegs(0)).util - 1.0).abs() < 1e-6);
    }

    #[test]
    fn threads_read_their_share_of_the_issue_slots() {
        let cfg = preset("simpipe-mt").unwrap();
        let w = cfg.inorder.issue_width as u64;
        let mut s = snapshot(1000, 0, 0);
        // One thread issues at full width, the others idle: it uses every
        // slot, which is 100%, not more.
        s.cores[0].thread_uops = vec![1000 * w, 0];
        let e = CpuEval { cfg: &cfg, w: &s };
        assert!((e.read(Probe::Thread(0, 0)).util - 1.0).abs() < 1e-6);
        s.cores[0].thread_uops = vec![500 * w, 250 * w];
        let e = CpuEval { cfg: &cfg, w: &s };
        assert!((e.read(Probe::Thread(0, 0)).util - 0.5).abs() < 1e-6);
        assert!((e.read(Probe::Thread(0, 1)).util - 0.25).abs() < 1e-6);
    }

    #[test]
    fn gpu_matrix_units_and_l2_traffic_read_what_the_cu_did() {
        let cfg = simpipe_core::gpu::preset("research-medium").unwrap();
        let st = matmul_matrix(&cfg);
        let w = GpuCtr::from_stats(&st);
        let e = GpuEval { cfg: &cfg, w: &w };
        let busy: u64 = st.sm_activity.iter().map(|a| a.matrix_busy.iter().sum::<u64>()).sum();
        assert!(busy > 0);
        let cu = (0..cfg.num_sms as u16).find(|&i| w.cus[i as usize].pipes[3].iter().sum::<u64>() > 0).unwrap();
        assert!(e.read(Probe::PipeKind(cu, 3), 0).util > 0.0);
        assert!(e.read(Probe::Pipe(cu, 3, 0), 0).util > 0.0 || e.read(Probe::Pipe(cu, 3, 1), 0).util > 0.0);
        // L2-bound requests are a part of the sector requests, and the wire
        // to the L2 reads them over what the LD/ST units can send.
        for c in &st.sm_activity {
            assert!(c.l2_requests <= c.mem_requests);
        }
        let c = &w.cus[cu as usize];
        let slots = c.pipes[2].len().max(cfg.ldst.units as usize) as f64 * (128 / cfg.sector_bytes) as f64;
        let want = c.l2_requests as f64 / (w.cycles as f64 * slots);
        assert!((e.read(Probe::FlowCuL2(cu), 0).util as f64 - want.min(1.0)).abs() < 1e-6);
        assert!(e.read(Probe::FlowCuL2(cu), 0).util <= e.read(Probe::FlowCuMem(cu), 0).util);
        // Every DRAM channel's controller reads that channel.
        assert_eq!(w.dram.ch_busy.len(), cfg.dram.channels as usize);
        let sum: u64 = w.dram.ch_busy.iter().sum();
        assert!(
            (e.read(Probe::GpuDram, 0).util as f64 - sum as f64 / (w.cycles as f64 * cfg.dram.channels as f64)).abs()
                < 1e-6
        );
    }

    #[test]
    fn ratio_clamps_and_handles_empty_intervals() {
        assert_eq!(ratio(5.0, 0.0), 0.0);
        assert_eq!(ratio(5.0, 10.0), 0.5);
        assert_eq!(ratio(50.0, 10.0), 1.0);
        assert_eq!(ratio(-1.0, 10.0), 0.0);
        assert_eq!(ratio(f64::NAN, 1.0), 0.0);
        assert_eq!(lane_share(&[], 0, 0), 0.0);
        // 10 cycles: 4 idle, 3 with one op, 3 with two ops.
        let h = [4, 3, 3];
        assert_eq!(lane_share(&h, 0, 10), 0.6);
        assert_eq!(lane_share(&h, 1, 10), 0.3);
        assert_eq!(lane_share(&h, 5, 10), 0.0);
    }

    fn snapshot(cycles: u64, rob_occ: u64, busy: u64) -> CpuCtr {
        let mut act = CoreActivity { rob_occ, fu_unit_busy: vec![vec![busy, busy / 2]], ..Default::default() };
        act.fetch_hist = vec![cycles / 2, cycles / 2];
        CpuCtr {
            cycles,
            cores: vec![CoreCtr { cycles, uops: cycles, act, ..Default::default() }],
            ..Default::default()
        }
    }

    #[test]
    fn interval_deltas() {
        let cfg = preset("ooo-medium").unwrap();
        let a = snapshot(1000, 1000 * 96, 900);
        let b = snapshot(1500, 1000 * 96 + 500 * 192, 1400);
        let w = b.since(&a);
        assert_eq!(w.cycles, 500);
        let e = CpuEval { cfg: &cfg, w: &w };
        // The interval had a full ROB (192 entries) and a fully busy ALU 0.
        assert!((e.read(Probe::Rob(0)).util - 1.0).abs() < 1e-6);
        assert!((e.read(Probe::Port(0, 0, 0)).util - 1.0).abs() < 1e-6);
        // The whole run: a half-full ROB.
        let e = CpuEval { cfg: &cfg, w: &a };
        assert!((e.read(Probe::Rob(0)).util - 0.5).abs() < 1e-6);
        // An idle interval (no cycles) reads 0, not NaN.
        let idle = a.since(&a);
        let e = CpuEval { cfg: &cfg, w: &idle };
        assert_eq!(e.read(Probe::Rob(0)).util, 0.0);
        assert_eq!(e.read(Probe::Fetch(0)).util, 0.0);
        // A restart (counters went backwards) falls back to the cumulative ones.
        assert_eq!(a.since(&b), a);
    }

    #[test]
    fn readings_of_a_real_run_are_fractions() {
        let src = "  .text\n_start:\n  li t0, 2000\n1: addi a0, a0, 1\n  sd a0, 0(sp)\n  ld a1, 0(sp)\n  \
                   addi t0, t0, -1\n  bnez t0, 1b\n  li a7, 93\n  ecall\n";
        for p in ["ooo-medium", "inorder-dual", "simpipe-mt"] {
            let cfg = preset(p).unwrap();
            let prog = simpipe_core::sim::Program::RiscvAsm(src.into());
            let st = simpipe_core::sim::Simulation::new(cfg.clone(), &prog, &[]).unwrap().run().unwrap();
            let w = CpuCtr::from_stats(&st);
            let e = CpuEval { cfg: &cfg, w: &w };
            let probes = [
                Probe::DirPred(0),
                Probe::Btb(0),
                Probe::Fetch(0),
                Probe::FetchQueue(0),
                Probe::DecodeLane(0, 0),
                Probe::Rob(0),
                Probe::StoreBuffer(0),
                Probe::Port(0, 0, 0),
                Probe::Commit(0),
                Probe::Cache(0, 1),
                Probe::Cache(0, 2),
                Probe::Dram,
                Probe::FlowMiss(0, 1),
            ];
            for pr in probes {
                let r = e.read(pr);
                assert!((0.0..=1.0).contains(&r.util), "{p} {pr:?}: {}", r.util);
                assert!(!e.detail(pr).is_empty());
            }
            assert!(e.read(Probe::Port(0, 0, 0)).util > 0.05, "{p}: the ALU worked");
        }
    }
}
