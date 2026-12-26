//! The memory side of the GPU: one L1 per CU, the crossbar and the L2
//! slices in front of the DRAM channels.
//!
//! With `l2_slices = 1` and an ideal crossbar (the defaults) this is one L2
//! shared by all L1s, exactly the hierarchy of earlier versions. Otherwise
//! the L2 is cut into `l2_slices` address-interleaved slices, each with its
//! share of the capacity, ports and MSHRs, and every L1 miss, store and
//! atomic crosses the crossbar to the slice that owns its address (see
//! [`crate::mem::xbar`]). Each slice sends its misses to the DRAM channel
//! that `dram.mapping` gives their address. Under the default `wide`
//! mapping the channel is offset by a hash of the address bits above the
//! column, so every slice spreads its misses over all channels; only with
//! `linear` or `bank_hash`, `xbar.interleave_bytes` equal to
//! `dram.interleave_bytes` and as many slices as channels (or a multiple)
//! does each slice feed exactly one channel.

use super::config::GpuConfig;
use crate::mem::{CacheConfig, CacheStats, Crossbar, MemSystem, XbarStats};
use serde::{Deserialize, Serialize};

/// The memory system of a launch and its cache nodes.
pub(crate) struct GpuMemory {
    pub ms: MemSystem,
    /// L2 slice nodes, in slice order.
    pub l2s: Vec<usize>,
    /// L1 node of each CU.
    pub l1s: Vec<usize>,
}

/// `total` split over `n` parts: part `i`'s share.
fn share(total: u32, n: u32, i: u32) -> u32 {
    total / n + u32::from(i < total % n)
}

/// Build the memory system of `cfg`.
pub(crate) fn build(cfg: &GpuConfig) -> GpuMemory {
    // DRAM timings converted to GPU cycles at the GPU clock.
    let mut ms = MemSystem::new(cfg.dram.at_clock(cfg.clock_ghz));
    let n = cfg.l2_slices.max(1);
    let l2s: Vec<usize> = (0..n)
        .map(|i| {
            let c = if n == 1 {
                cfg.l2.clone()
            } else {
                CacheConfig {
                    name: format!("{}.s{i}", cfg.l2.name),
                    size_kb: share(cfg.l2.size_kb, n, i),
                    ports: share(cfg.l2.ports, n, i),
                    mshrs: share(cfg.l2.mshrs, n, i),
                    ..cfg.l2.clone()
                }
            };
            ms.add_cache(c, None)
        })
        .collect();
    let l1s: Vec<usize> = (0..cfg.num_sms)
        .map(|id| {
            let mut l1cfg = cfg.l1.clone();
            l1cfg.name = format!("l1d.sm{id}");
            ms.add_cache(l1cfg, Some(l2s[0]))
        })
        .collect();
    if n > 1 || !cfg.xbar.is_ideal() {
        let mut x = Crossbar::new(cfg.xbar, l2s.clone());
        for &l in &l1s {
            x.attach(l);
        }
        ms.set_crossbar(x);
    }
    GpuMemory { ms, l2s, l1s }
}

/// Activity of one L2 slice.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct L2SliceStats {
    pub accesses: u64,
    pub hits: u64,
    pub misses: u64,
    /// Cycles requests waited for one of the slice's ports.
    pub port_stall_cycles: u64,
    /// Cycles demand misses waited for one of the slice's MSHRs.
    pub mshr_stall_cycles: u64,
    /// MSHR occupancy (sum over misses of the cycles an MSHR was held).
    pub mshr_busy_cycles: u64,
    /// Most MSHR entries live at once.
    pub mshr_peak_live: u64,
    /// Misses whose MSHR made more than `mshrs` entries live at some cycle.
    pub mshr_overruns: u64,
}

/// Sum of the statistics of several caches (every counter; the peak of
/// live MSHR entries is the largest one).
pub(crate) fn sum_stats<'a>(all: impl IntoIterator<Item = &'a CacheStats>) -> CacheStats {
    let mut acc = serde_json::Map::new();
    for s in all {
        if let serde_json::Value::Object(m) = serde_json::to_value(s).expect("cache stats serialize") {
            for (k, v) in m {
                let x = v.as_u64().unwrap_or(0);
                let e = acc.entry(k.clone()).or_insert(serde_json::Value::from(0u64));
                let y = e.as_u64().unwrap_or(0);
                *e = serde_json::Value::from(if k == "mshr_peak_live" { y.max(x) } else { y + x });
            }
        }
    }
    serde_json::from_value(serde_json::Value::Object(acc)).unwrap_or_default()
}

/// The L2 counters (all slices together), the per-slice activity (empty
/// for one slice) and the crossbar counters (default without a crossbar).
pub(crate) fn l2_stats(ms: &MemSystem, l2s: &[usize]) -> (CacheStats, Vec<L2SliceStats>, XbarStats) {
    if l2s.len() == 1 {
        let x = ms.xbar.as_ref().map(|x| x.stats.clone()).unwrap_or_default();
        return (ms.caches[l2s[0]].stats_now(), Vec::new(), x);
    }
    let now: Vec<CacheStats> = l2s.iter().map(|&n| ms.caches[n].stats_now()).collect();
    let total = sum_stats(now.iter());
    let slices = now
        .iter()
        .map(|c| L2SliceStats {
            accesses: c.accesses,
            hits: c.hits,
            misses: c.misses,
            port_stall_cycles: c.port_stall_cycles,
            mshr_stall_cycles: c.mshr_stall_cycles,
            mshr_busy_cycles: c.mshr_busy_cycles,
            mshr_peak_live: c.mshr_peak_live,
            mshr_overruns: c.mshr_overruns,
        })
        .collect();
    let x = ms.xbar.as_ref().map(|x| x.stats.clone()).unwrap_or_default();
    (total, slices, x)
}

/// L2 demand accesses (with upper-level prefetch requests) and misses over
/// all slices, for the memory timeline.
pub(crate) fn l2_counts(ms: &MemSystem, l2s: &[usize]) -> (u64, u64) {
    l2s.iter().fold((0, 0), |(a, m), &n| {
        let s = &ms.caches[n].stats;
        (a + s.accesses + s.prefetch_requests, m + s.misses)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{preset, Gpu};

    #[test]
    fn one_slice_and_an_ideal_crossbar_build_the_classic_hierarchy() {
        let g = build(&preset("edu-small").unwrap());
        assert_eq!(g.l2s.len(), 1);
        assert!(g.ms.xbar.is_none());
        assert!(g.l1s.iter().all(|&l| g.ms.caches[l].next == Some(g.l2s[0])));
    }

    #[test]
    fn slices_split_the_l2_evenly() {
        let mut c = preset("edu-small").unwrap();
        c.l2_slices = 4;
        let g = build(&c);
        assert_eq!(g.l2s.len(), 4);
        for &s in &g.l2s {
            let cc = &g.ms.caches[s].cfg;
            assert_eq!(cc.size_kb, c.l2.size_kb / 4);
            assert_eq!(cc.ports, c.l2.ports / 4);
            assert_eq!(cc.mshrs, c.l2.mshrs / 4);
        }
        assert!(g.ms.xbar.is_some());
    }

    #[test]
    fn slice_validation() {
        let mut c = preset("edu-tiny").unwrap();
        c.l2_slices = 8; // edu-tiny's L2 has 4 ports in total
        assert!(Gpu::new(c.clone()).is_err());
        c.l2_slices = 0;
        assert!(Gpu::new(c.clone()).is_err());
        c.l2_slices = 1;
        c.xbar.interleave_bytes = 48;
        assert!(Gpu::new(c).is_err());
    }
}
