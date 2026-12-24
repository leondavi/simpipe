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
use simpipe_core::stats::{CoreActivity, SimStats};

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
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CacheCtr {
    pub accesses: u64,
    pub misses: u64,
    pub writebacks: u64,
    pub mshr_busy: u64,
}

/// Counters of a CPU snapshot (cumulative) or of an interval (a difference).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuCtr {
    pub cycles: u64,
    pub cores: Vec<CoreCtr>,
    pub caches: Vec<(String, CacheCtr)>,
    pub dram_busy: u64,
    pub dram_bytes: u64,
    pub dram_reads: u64,
    pub dram_writes: u64,
}

impl CpuCtr {
    pub fn from_stats(st: &SimStats) -> Self {
        CpuCtr {
            cycles: st.cycles,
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
                })
                .collect(),
            caches: st
                .caches
                .iter()
                .map(|c| {
                    let s = &c.stats;
                    (
                        c.name.clone(),
                        CacheCtr {
                            accesses: s.accesses + s.prefetch_requests,
                            misses: s.misses,
                            writebacks: s.writebacks,
                            mshr_busy: s.mshr_busy_cycles,
                        },
                    )
                })
                .collect(),
            dram_busy: st.dram.bus_busy_cycles,
            dram_bytes: st.dram.bytes,
            dram_reads: st.dram.reads,
            dram_writes: st.dram.writes,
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
            cores: self.cores.iter().zip(&prev.cores).map(|(c, p)| core(c, p)).collect(),
            caches: self
                .caches
                .iter()
                .zip(&prev.caches)
                .map(|((n, c), (_, p))| {
                    (
                        n.clone(),
                        CacheCtr {
                            accesses: sub(c.accesses, p.accesses),
                            misses: sub(c.misses, p.misses),
                            writebacks: sub(c.writebacks, p.writebacks),
                            mshr_busy: sub(c.mshr_busy, p.mshr_busy),
                        },
                    )
                })
                .collect(),
            dram_busy: sub(self.dram_busy, prev.dram_busy),
            dram_bytes: sub(self.dram_bytes, prev.dram_bytes),
            dram_reads: sub(self.dram_reads, prev.dram_reads),
            dram_writes: sub(self.dram_writes, prev.dram_writes),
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

impl CpuEval<'_> {
    fn ooo(&self) -> bool {
        self.cfg.model == CoreModel::Ooo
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

    /// Statistics name of a cache level of core `k`.
    pub fn cache_name(&self, k: u16, lvl: u8) -> String {
        let base = LEVELS[lvl.min(3) as usize];
        if self.cfg.cores > 1 && lvl < 3 {
            format!("{base}.{k}")
        } else {
            base.to_string()
        }
    }

    fn cache(&self, k: u16, lvl: u8) -> Option<&CacheCtr> {
        let n = self.cache_name(k, lvl);
        self.w.caches.iter().find(|(c, _)| *c == n).map(|(_, c)| c)
    }

    /// Cycles of the window for core `k` (the chip's for shared parts).
    fn cyc(&self, k: u16) -> u64 {
        self.core(k).map(|c| c.cycles).unwrap_or(self.w.cycles)
    }

    pub fn read(&self, p: Probe) -> Reading {
        let none = CoreCtr::default();
        let k = match p {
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
        };
        let c = self.core(k).unwrap_or(&none);
        let cy = c.cycles as f64;
        let a = &c.act;
        let o = &self.cfg.ooo;
        let io = &self.cfg.inorder;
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
                let cap = if self.ooo() { o.fetch_buffer as f64 } else { (io.threads * io.fetch_queue) as f64 };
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
            Probe::IntRegs(_) => {
                Reading::of(ratio(a.int_regs_occ as f64, cy * o.int_phys_regs.saturating_sub(32).max(1) as f64))
            }
            Probe::FpRegs(_) => {
                Reading::of(ratio(a.fp_regs_occ as f64, cy * o.fp_phys_regs.saturating_sub(32).max(1) as f64))
            }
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
                let n = c.thread_insts.get(t as usize).copied().unwrap_or(0);
                Reading::of(ratio(n as f64, cy * self.issue_width() as f64 / io.threads.max(1) as f64))
            }
            Probe::FlowFetch(_) => Reading::of(ratio(a.fetched as f64, cy * self.fetch_width() as f64)),
            Probe::FlowRename(_) => Reading::of(ratio(a.renamed as f64, cy * o.rename_width as f64)),
            Probe::FlowLoads(_) | Probe::FlowStores(_) => {
                let (n, pool) = if matches!(p, Probe::FlowLoads(_)) { (c.loads, "load") } else { (c.stores, "store") };
                let units = self.fus().iter().find(|f| f.name == pool).map(|f| f.count).unwrap_or(1).max(1);
                Reading::of(ratio(n as f64, cy * units as f64))
            }
            Probe::Cache(_, lvl) => {
                let Some(cc) = self.cache_cfg(lvl) else { return Reading::default() };
                let cyc = if lvl == 3 { self.w.cycles } else { c.cycles } as f64;
                match self.cache(k, lvl) {
                    Some(s) => Reading::with(
                        ratio(s.accesses as f64, cyc * cc.ports.max(1) as f64),
                        ratio(s.mshr_busy as f64, cyc * cc.mshrs.max(1) as f64),
                        Extra::Mshr,
                    ),
                    None => Reading::default(),
                }
            }
            Probe::FlowMiss(_, lvl) => {
                // Misses and write-backs of `lvl` over the next level's ports.
                let Some(s) = self.cache(k, lvl) else { return Reading::default() };
                let next_ports = match lvl {
                    0 | 1 => self.cache_cfg(2).or(self.cache_cfg(3)).map(|c| c.ports),
                    2 => self.cache_cfg(3).map(|c| c.ports),
                    _ => None,
                };
                match next_ports {
                    Some(np) => Reading::of(ratio((s.misses + s.writebacks) as f64, self.cyc(k) as f64 * np as f64)),
                    None => self.read(Probe::Dram),
                }
            }
            Probe::Dram => Reading::of(ratio(
                self.w.dram_busy as f64,
                self.w.cycles as f64 * self.cfg.mem.dram.channels.max(1) as f64,
            )),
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
                row("Definition", "cycles fetching / cycles".into());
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
            Probe::IntRegs(_) | Probe::FpRegs(_) => {
                let (occ, cap) = if matches!(p, Probe::IntRegs(_)) {
                    (a.int_regs_occ, o.int_phys_regs)
                } else {
                    (a.fp_regs_occ, o.fp_phys_regs)
                };
                row("Mean renamed registers", format!("{:.1}", occ as f64 / cy.max(1) as f64));
                row("Physical registers", cap.to_string());
                row("Definition", "mean renamed registers in use / rename pool".into());
            }
            Probe::Port(_, pool, u) => {
                let b = a.fu_unit_busy.get(pool as usize).and_then(|v| v.get(u as usize)).copied().unwrap_or(0);
                if let Some(f) = self.fus().get(pool as usize) {
                    row("Pool", format!("{} (unit {} of {})", f.name, u + 1, f.count));
                    let ops: Vec<&str> = f.ops.iter().map(|o| o.class.name()).collect();
                    row("Operations", ops.join(", "));
                }
                row("Busy cycles", num(b));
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
            Probe::ExecStage(_, _) | Probe::Core(_) | Probe::FlowIssue(_) => {
                row("Micro-ops issued", num(a.issued));
                row("Rate", rate(a.issued, cy));
                row("IPC", format!("{:.3}", c.insts as f64 / cy.max(1) as f64));
                row("Definition", "issued / (cycles x issue width)".into());
            }
            Probe::Thread(_, t) => {
                row("Instructions", num(c.thread_insts.get(t as usize).copied().unwrap_or(0)));
                row("Definition", "issued / (cycles x issue width / threads)".into());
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
                if let (Some(s), Some(cc)) = (self.cache(k, lvl), self.cache_cfg(lvl)) {
                    let cyc = if lvl == 3 { self.w.cycles } else { cy };
                    row("Accesses", num(s.accesses));
                    row(
                        "Misses",
                        format!("{} ({:.1}%)", num(s.misses), ratio(s.misses as f64, s.accesses as f64) * 100.0),
                    );
                    row("Ports / MSHRs", format!("{} / {}", cc.ports, cc.mshrs));
                    let m = ratio(s.mshr_busy as f64, cyc as f64 * cc.mshrs.max(1) as f64);
                    row("MSHR occupancy", pct(m));
                    row("Definition", "accesses / (cycles x ports)".into());
                }
            }
            Probe::Dram => {
                let d = &self.cfg.mem.dram;
                row("Reads / writes", format!("{} / {}", num(self.w.dram_reads), num(self.w.dram_writes)));
                row("Bytes", num(self.w.dram_bytes));
                row("Channels", d.channels.to_string());
                let bw = self.w.dram_bytes as f64 / self.w.cycles.max(1) as f64;
                row("Bandwidth", format!("{bw:.2} B/cycle of {:.0}", d.bytes_per_cycle * d.channels as f64));
                row("Definition", "data-bus busy cycles / (cycles x channels)".into());
            }
            _ => {}
        }
        v
    }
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
    pub pipes: [Vec<u64>; 3],
    pub smem: u64,
    pub requests: u64,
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
    pub cus: Vec<CuCtr>,
    pub l2_accesses: u64,
    pub l2_misses: u64,
    pub l2_mshr: u64,
    pub dram_busy: u64,
    pub dram_bytes: u64,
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
                    pipes: [a.alu_busy, a.sfu_busy, a.ldst_busy],
                    smem: a.smem_busy,
                    requests: a.mem_requests,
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
            cus,
            l2_accesses: st.l2.accesses + st.l2.prefetch_requests,
            l2_misses: st.l2.misses,
            l2_mshr: st.l2.mshr_busy_cycles,
            dram_busy: st.dram.bus_busy_cycles,
            dram_bytes: st.dram.bytes,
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
            dram_busy: sub(self.dram_busy, prev.dram_busy),
            dram_bytes: sub(self.dram_bytes, prev.dram_bytes),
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

pub const PIPE_NAMES: [&str; 3] = ["ALU", "SFU", "LD/ST"];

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
                let b = cu_of(i).pipes[k.min(2) as usize].get(u as usize).copied().unwrap_or(0);
                Reading::of(ratio(b as f64, cy))
            }
            Probe::PipeKind(i, k) => {
                let v = &cu_of(i).pipes[k.min(2) as usize];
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
            Probe::GpuDram => Reading::of(ratio(self.w.dram_busy as f64, cy * self.cfg.dram.channels.max(1) as f64)),
            Probe::FlowCuMem(i) => Reading::of(ratio(cu_of(i).requests as f64, cy * self.cfg.ldst.units.max(1) as f64)),
            Probe::FlowCluster(first, n) => {
                let req: u64 = (first..first + n).map(|i| cu_of(i).requests).sum();
                Reading::of(ratio(req as f64, cy * n.max(1) as f64 * self.cfg.ldst.units.max(1) as f64))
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
                let b = c.pipes[k.min(2) as usize].get(u as usize).copied().unwrap_or(0);
                row("Unit", format!("{} {}", PIPE_NAMES[k.min(2) as usize], u + 1));
                row("Busy cycles", num(b));
                row("Definition", "busy cycles / cycles".into());
            }
            Probe::PipeKind(i, k) => {
                let c = self.cu(i).unwrap_or(&none);
                row("Units", c.pipes[k.min(2) as usize].len().to_string());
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
                row("Bytes", num(self.w.dram_bytes));
                let bw = self.w.dram_bytes as f64 / cy.max(1) as f64;
                row("Bandwidth", format!("{bw:.1} B/cycle"));
                row("Definition", "data-bus busy cycles / (cycles x channels)".into());
            }
            Probe::FlowCuMem(i) => {
                row("Sector requests", num(self.cu(i).map(|c| c.requests).unwrap_or(0)));
            }
            Probe::FlowCluster(first, n) => {
                let req: u64 = (first..first + n).map(|i| self.cu(i).map(|c| c.requests).unwrap_or(0)).sum();
                row("Sector requests", num(req));
            }
            _ => {}
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simpipe_core::config::preset;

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
