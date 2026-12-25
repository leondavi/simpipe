//! [`Simulation::cores_snapshot`]: the live view of the cores and threads
//! (types in [`crate::cores`]).

use super::*;
use crate::cores::{CacheSnapshot, CoherenceSummary, CoreSample, CoreSnapshot, CoresQuery, CoresSnapshot, HISTORY_LEN};
use crate::threads::inspect::stack_and_tls;

impl Simulation {
    /// A snapshot of every core and thread right now (see [`crate::cores`]),
    /// with the default [`CoresQuery`]. It changes nothing in the
    /// simulation: results are the same whether and how often it is called.
    pub fn cores_snapshot(&mut self) -> CoresSnapshot {
        self.cores_snapshot_with(&CoresQuery::default())
    }

    /// [`Simulation::cores_snapshot`] with the given depth of detail.
    pub fn cores_snapshot_with(&mut self, q: &CoresQuery) -> CoresSnapshot {
        let now = self.now;
        let ncores = self.cores.len();
        let mut out = CoresSnapshot {
            cycle: now,
            isa: self.isa.name().into(),
            model: match self.cfg.model {
                CoreModel::Ooo => "ooo".into(),
                CoreModel::InOrder => "inorder".into(),
            },
            multithreaded: self.process.is_some(),
            done: self.is_done(),
            freq_ghz: self.cfg.freq_ghz,
            sample_interval: self.sample_interval(),
            ..Default::default()
        };
        let mut cores: Vec<CoreSnapshot> = Vec::with_capacity(ncores);
        for (k, c) in self.cores.iter_mut().enumerate() {
            let mut cs = CoreSnapshot { core: k as u32, ..Default::default() };
            let (mispredicts, accuracy, end) = match c {
                Core::Ooo(core) => {
                    core.inspect(now, q, &mut cs);
                    (core.bpred.stats.mispredicts, core.bpred.stats.accuracy(), core.stats.cycles)
                }
                Core::InOrder(core) => {
                    core.inspect(now, q, &mut cs);
                    (core.bpred.stats.mispredicts, core.bpred.stats.accuracy(), core.stats.cycles)
                }
            };
            // A finished core stopped counting cycles when it finished.
            cs.cycles = if cs.done && end > 0 { end } else { now };
            let cyc = cs.cycles.max(1) as f64;
            cs.ipc = cs.insts as f64 / cyc;
            cs.branch_mpki = if cs.insts > 0 { mispredicts as f64 * 1000.0 / cs.insts as f64 } else { 0.0 };
            cs.branch_accuracy = accuracy;
            for h in cs.contexts.iter_mut() {
                h.context = (h.hw_thread as usize * ncores + k) as u32;
                h.ipc = h.insts as f64 / cyc;
            }
            let hist = &self.core_hist[k];
            cs.ipc_recent = hist.back().map(|s| s.ipc);
            cs.history = hist.iter().copied().collect();
            cores.push(cs);
        }
        // Caches: private ones to their core, the others shared.
        let insts: u64 = cores.iter().map(|c| c.insts).sum();
        for (n, cache) in self.mem.caches.iter().enumerate() {
            let owner = self.cache_core.get(n).copied().flatten();
            let own = owner.and_then(|k| cores.get(k)).map(|c| c.insts).unwrap_or(insts);
            let st = &cache.stats;
            let snap = CacheSnapshot {
                name: cache.cfg.name.clone(),
                accesses: st.accesses,
                misses: st.misses,
                miss_rate: st.miss_rate(),
                mpki: if own > 0 { st.misses as f64 * 1000.0 / own as f64 } else { 0.0 },
            };
            match owner.and_then(|k| cores.get_mut(k)) {
                Some(c) => c.caches.push(snap),
                None => out.shared_caches.push(snap),
            }
        }
        let order = |n: &str| ["l1i", "l1d", "l2", "l3"].iter().position(|o| n.starts_with(o)).unwrap_or(9);
        for c in cores.iter_mut() {
            c.caches.sort_by(|a, b| (order(&a.name), &a.name).cmp(&(order(&b.name), &b.name)));
        }
        // The process: its threads, and who runs on each hardware context.
        if let Some(p) = &self.process {
            let proc = crate::threads::locked(&p.proc);
            let mut ps = proc.inspect(ncores, q.registers);
            let tids = proc.context_tids();
            drop(proc);
            for c in cores.iter_mut() {
                for h in c.contexts.iter_mut() {
                    h.guest_tid = tids.get(h.context as usize).copied().flatten();
                    // A context whose thread left (blocked, exited) only
                    // drains the instructions still in flight.
                    if h.guest_tid.is_none() && h.state == crate::cores::ThreadState::Running {
                        h.state = crate::cores::ThreadState::Idle;
                    }
                    if let Some(g) = h.guest_tid.and_then(|t| ps.threads.iter().find(|g| g.tid == t)) {
                        (h.sp, h.tls) = (g.sp, g.tls);
                        h.futex = g.futex;
                    }
                }
            }
            ps.coherence = self.mem.uncore.as_ref().and_then(|u| u.coherence_stats()).map(|s| CoherenceSummary {
                protocol: s.protocol,
                c2c_transfers: s.c2c_transfers,
                invalidations: s.invalidations,
                upgrades: s.upgrades,
                coherence_misses: s.coherence_misses,
                true_sharing_misses: s.true_sharing_misses,
                false_sharing_misses: s.false_sharing_misses,
            });
            out.process = Some(ps);
        } else if q.registers {
            for (c, core) in cores.iter_mut().zip(self.cores.iter_mut()) {
                for (h, th) in c.contexts.iter_mut().zip(core.threads()) {
                    if h.state != crate::cores::ThreadState::Exited {
                        (h.sp, h.tls) = stack_and_tls(&th.fe.regs());
                    }
                }
            }
        }
        out.cores = cores;
        out
    }

    /// Append each core's state to its history (at every sampling interval).
    pub(super) fn record_core_history(&mut self, now: Cycle) {
        for (k, c) in self.cores.iter().enumerate() {
            let (insts, (window, queue, mem)) = match c {
                Core::Ooo(core) => (core.stats.insts, core.occupancy_fracs()),
                Core::InOrder(core) => (c.insts(), core.occupancy_fracs()),
            };
            let h = &mut self.core_hist[k];
            let (c0, i0) = h.back().map(|s| (s.cycle, s.insts)).unwrap_or((0, 0));
            let dc = now.saturating_sub(c0).max(1);
            if h.len() >= HISTORY_LEN {
                h.pop_front();
            }
            h.push_back(CoreSample {
                cycle: now,
                insts,
                ipc: insts.saturating_sub(i0) as f64 / dc as f64,
                window,
                queue,
                mem,
            });
        }
    }
}
