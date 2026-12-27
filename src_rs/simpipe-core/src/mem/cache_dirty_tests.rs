//! Dirty data is never lost (tests only): every store reaches memory once
//! the hierarchy is flushed, whatever the write policies, inclusion,
//! replacement and prefetchers, and however far misses are in flight.

use std::collections::HashMap;

use super::*;
use crate::mem::dram::check::Rng;

/// The line of `l1` holding address 0, replaced by a later fill of its set
/// while its miss is in flight: two reads of other lines of the set after
/// it, in a 2-way cache.
fn replaced_in_flight(m: &mut MemSystem, node: usize) {
    let stride = m.caches[node].num_sets() as u64 * m.caches[node].line_bytes() as u64;
    m.access(node, 0, AccessKind::Read, 0, 0);
    m.access(node, stride, AccessKind::Read, 0, 1);
    m.access(node, 2 * stride, AccessKind::Read, 0, 2);
    assert!(!m.caches[node].contains(0), "the line was replaced");
}

/// A store that merges into the miss of a line already replaced has the
/// line written to the next level when the data arrives, once per miss
/// while that level holds it dirty.
#[test]
fn a_store_merging_into_a_replaced_line_reaches_memory() {
    for partial in [false, true] {
        let mut m = MemSystem::new(DramConfig { t_refi: 0, ..DramConfig::default() });
        m.dram.wlog = Some(Vec::new());
        let l2 =
            m.add_cache(CacheConfig { name: "l2".into(), size_kb: 64, assoc: 8, mshrs: 8, ..Default::default() }, None);
        let l1 = m.add_cache(
            CacheConfig { name: "l1".into(), size_kb: 4, assoc: 2, mshrs: 8, ..Default::default() },
            Some(l2),
        );
        replaced_in_flight(&mut m, l1);
        let wb = m.caches[l1].stats.writebacks;
        let store = |m: &mut MemSystem, a: u64, t: u64| {
            if partial {
                m.store(l1, a, 4, 0, t)
            } else {
                m.access(l1, a, AccessKind::Write, 0, t)
            }
        };
        let t = store(&mut m, 8, 3);
        assert_eq!(m.caches[l1].stats.mshr_merges, 1, "the store merged into the miss");
        assert_eq!(m.caches[l1].stats.writebacks, wb + 1);
        assert_eq!(m.caches[l2].is_dirty(0), Some(true), "the line is dirty below");
        // A second store merging into the same miss: written back once.
        let t = t.max(store(&mut m, 16, 4));
        assert_eq!(m.caches[l1].stats.mshr_merges, 2);
        assert_eq!(m.caches[l1].stats.writebacks, wb + 1, "one write-back per miss");
        m.advance(t + 1000);
        m.write_back_dirty(l1, t + 1000);
        m.write_back_dirty(l2, t + 1000);
        m.dram.drain_writes(t + 1000);
        assert!(m.dram.wlog.as_ref().unwrap().contains(&0), "the store to line 0 never reached memory");
    }
}

/// The write half of an atomic performed at a write-validate level (the
/// GPU L2) whose line was replaced while the atomic's read was in flight.
#[test]
fn an_atomic_on_a_replaced_line_reaches_memory() {
    let mut m = MemSystem::new(DramConfig { t_refi: 0, ..DramConfig::default() });
    m.dram.wlog = Some(Vec::new());
    let l2 = m.add_cache(
        CacheConfig {
            name: "l2".into(),
            size_kb: 4,
            assoc: 2,
            mshrs: 8,
            line_bytes: 32,
            write_miss: WriteMiss::Validate,
            ..Default::default()
        },
        None,
    );
    replaced_in_flight(&mut m, l2);
    // The atomic's read merges into the miss in flight, then its write.
    let t = m.access(l2, 4, AccessKind::Read, 0, 3);
    assert!(!m.mark_dirty(l2, 4), "the line is gone");
    m.write_back_bytes(l2, 0, 32, t);
    m.advance(t + 1000);
    m.write_back_dirty(l2, t + 1000);
    m.dram.drain_writes(t + 1000);
    assert!(m.dram.wlog.as_ref().unwrap().contains(&0), "the atomic's data never reached memory");
}

#[allow(clippy::too_many_arguments)]
fn level(
    name: &str,
    kb: u32,
    assoc: u32,
    mshrs: u32,
    wm: WriteMiss,
    inc: Inclusion,
    rp: Replacement,
    pf: Prefetcher,
    lb: u32,
) -> CacheConfig {
    CacheConfig {
        name: name.into(),
        size_kb: kb,
        assoc,
        mshrs,
        line_bytes: lb,
        write_miss: wm,
        inclusion: inc,
        replacement: rp,
        prefetcher: pf,
        hit_latency: 4,
        ..Default::default()
    }
}

/// Over three-level hierarchies (every write-miss policy of the L1 and L2,
/// every inclusion of the L2 and L3, every replacement policy, the
/// prefetchers, 32- and 64-byte lines, whole-line and partial stores),
/// random traffic with misses in flight: after flushing every level, no
/// line's latest store came after its latest write to DRAM. The level
/// statistics stay consistent.
#[test]
fn no_store_is_lost_in_any_hierarchy() {
    let wms = [WriteMiss::Fetch, WriteMiss::Validate, WriteMiss::NoAllocate];
    let incs = [Inclusion::NonInclusive, Inclusion::Inclusive, Inclusion::Exclusive];
    let rps = [
        Replacement::Lru,
        Replacement::Plru,
        Replacement::Srrip,
        Replacement::Drrip,
        Replacement::Ship,
        Replacement::Random,
    ];
    let pfs = [
        Prefetcher::None,
        Prefetcher::NextLine { degree: 2 },
        Prefetcher::Stride { degree: 2, table: 16 },
        Prefetcher::Stream { degree: 2, distance: 8, streams: 4 },
        Prefetcher::BestOffset { degree: 1 },
    ];
    // Debug builds check one hierarchy in five.
    let every = if cfg!(debug_assertions) { 5 } else { 1 };
    let (mut runs, mut lost_lines) = (0usize, 0usize);
    let mut seed = 99u64;
    let mut fails = Vec::new();
    for &wm1 in &wms {
        for &wm2 in &wms {
            for &inc2 in &incs {
                for &inc3 in &incs {
                    for (ri, rp) in rps.iter().enumerate() {
                        for lb in [64u32, 32] {
                            for partial in [false, true] {
                                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                runs += 1;
                                if runs % every != 0 {
                                    continue;
                                }
                                let pf = pfs[(ri + runs) % pfs.len()].clone();
                                let mut m = MemSystem::new(DramConfig { write_queue: 8, ..DramConfig::default() });
                                m.dram.wlog = Some(Vec::new());
                                let l3 = m.add_cache(
                                    level("l3", 16, 8, 8, WriteMiss::Fetch, inc3, rp.clone(), Prefetcher::None, lb),
                                    None,
                                );
                                let l2 =
                                    m.add_cache(level("l2", 4, 4, 6, wm2, inc2, rp.clone(), pf.clone(), lb), Some(l3));
                                let l1 = m.add_cache(
                                    level(
                                        "l1",
                                        1,
                                        2,
                                        4,
                                        wm1,
                                        Inclusion::NonInclusive,
                                        Replacement::Lru,
                                        Prefetcher::None,
                                        lb,
                                    ),
                                    Some(l2),
                                );
                                let mut r = Rng(seed | 1);
                                let mut last_store: HashMap<u64, u64> = HashMap::new();
                                let mut last_wb: HashMap<u64, u64> = HashMap::new();
                                let line = |a: u64| a / lb as u64;
                                let (mut t, mut seq) = (0u64, 0u64);
                                for _ in 0..3000 {
                                    seq += 1;
                                    t += r.next() % 6;
                                    m.advance(t);
                                    // 256 lines, a few of them hot.
                                    let a = if r.next().is_multiple_of(4) { r.next() % 8 } else { r.next() % 256 }
                                        * lb as u64
                                        + (r.next() % (lb as u64 / 4)) * 4;
                                    let before = m.dram.wlog.as_ref().unwrap().len();
                                    if r.next().is_multiple_of(3) {
                                        let pc = 0x100 + (r.next() % 4) * 4;
                                        if partial {
                                            m.store(l1, a, 4, pc, t);
                                        } else {
                                            m.access(l1, a, AccessKind::Write, pc, t);
                                        }
                                        last_store.insert(line(a), seq);
                                    } else {
                                        m.access(l1, a, AccessKind::Read, 0x200 + (r.next() % 4) * 4, t);
                                    }
                                    for &w in &m.dram.wlog.as_ref().unwrap()[before..] {
                                        last_wb.insert(line(w), seq);
                                    }
                                }
                                seq += 1;
                                t += 100_000;
                                m.advance(t);
                                let before = m.dram.wlog.as_ref().unwrap().len();
                                for n in [l1, l2, l3] {
                                    m.write_back_dirty(n, t);
                                }
                                m.dram.drain_writes(t);
                                for &w in &m.dram.wlog.as_ref().unwrap()[before..] {
                                    last_wb.insert(line(w), seq);
                                }
                                let lost =
                                    last_store.iter().filter(|(l, &s)| last_wb.get(l).is_none_or(|&w| w < s)).count();
                                if lost > 0 {
                                    lost_lines += lost;
                                    fails.push(format!(
                                        "l1 {wm1:?} l2 {wm2:?} {inc2:?} l3 {inc3:?} {rp:?} {pf:?} {lb} B partial {partial}: {lost} lines"
                                    ));
                                }
                                m.settle_mshr_stats();
                                for n in [l1, l2, l3] {
                                    let s = &m.caches[n].stats;
                                    let name = &m.caches[n].cfg.name;
                                    assert_eq!(s.accesses, s.hits + s.misses, "{name}");
                                    assert!(
                                        s.mshr_overruns == 0 && s.mshr_peak_live <= m.caches[n].cfg.mshrs as u64,
                                        "{name}"
                                    );
                                    assert!(s.late_prefetches <= s.useful_prefetches, "{name}");
                                    assert!(s.mshr_merges <= s.misses, "{name}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{lost_lines} lines lost in {} of {runs} hierarchies:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
