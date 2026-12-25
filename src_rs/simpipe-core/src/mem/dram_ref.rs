//! Cycle-by-cycle reference DRAM controller, used only to validate the
//! latency-returning model of [`super::dram`].
//!
//! It is a conventional event-driven controller: per channel, a read queue
//! and a write queue; every cycle it issues at most one column command, chosen by
//! FR-FCFS-Cap (the oldest ready row hit, else the row command of the oldest
//! request that can make progress, on a separate row command bus) or FCFS. Writes are served in write mode,
//! entered at the high watermark or when no read waits, and left below the
//! low watermark once reads wait. It enforces
//! the same constraints as the model (tRCD, tRP, tRAS, tCCD/burst, tRRD,
//! tFAW, tWTR, tRTW, tRTP, tWR, the write latency CWL, all-bank refresh, page policy, one data burst at a time
//! on the channel bus, and with bank groups tCCD_L, tRRD_L and tWTR_L within
//! a group) with the textbook mechanics instead of the model's closed forms,
//! so the two can be compared on the same traces. Timings are in core cycles
//! (convert a configuration with `DramConfig::at_clock` first).

use std::collections::VecDeque;

use super::dram::{Dram, DramConfig, DramScheduler, PagePolicy};
use crate::types::{Addr, Cycle};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Req {
    pub t: Cycle,
    pub addr: Addr,
    pub write: bool,
    pub bytes: u32,
}

#[derive(Clone, Copy)]
struct Pend {
    id: usize,
    bank: usize,
    row: u64,
}

#[derive(Clone, Copy, Default)]
struct Bank {
    open: Option<u64>,
    act: Cycle,
    next_act: Cycle,
    next_pre: Cycle,
    next_col: Cycle,
    last_use: Cycle,
    streak: u32,
}

struct Chan {
    banks: Vec<Bank>,
    rq: Vec<Pend>,
    wq: Vec<Pend>,
    acts: VecDeque<Cycle>,
    /// The data bus is busy until this time (fractional cycles: bursts
    /// shorter than a cycle share one).
    bus_free: f64,
    last_wr_end: Cycle,
    last_rd_col: Option<Cycle>,
    drain: bool,
    next_ref: Cycle,
    ref_pending: bool,
    /// Per bank group: earliest next column (tCCD_L), latest activate
    /// (tRRD_L) and end of the latest write data (tWTR_L).
    grp_next_col: Vec<Cycle>,
    grp_last_act: Vec<Option<Cycle>>,
    grp_wr_end: Vec<Cycle>,
}

/// Simulate `trace` (sorted by arrival time); returns the completion cycle
/// of every read (0 for writes) and the row hit count.
pub(crate) fn run(cfg: &DramConfig, trace: &[Req]) -> (Vec<Cycle>, u64) {
    let map = Dram::new(cfg.clone());
    let nch = cfg.channels.max(1) as usize;
    let nb = cfg.banks.max(1) as usize;
    let half = cfg.overhead as Cycle / 2;
    let (cas, rcd, rp, ras, rrd, faw) = (
        cfg.t_cas as Cycle,
        cfg.t_rcd as Cycle,
        cfg.t_rp as Cycle,
        cfg.t_ras as Cycle,
        cfg.t_rrd as Cycle,
        cfg.t_faw as Cycle,
    );
    let (wtr, rtw, refi, rfc) = (cfg.t_wtr as Cycle, cfg.t_rtw as Cycle, cfg.t_refi as Cycle, cfg.t_rfc as Cycle);
    let (cwl, wr, rtp) = (cfg.t_cwl as Cycle, cfg.t_wr as Cycle, cfg.t_rtp as Cycle);
    // Bank groups: the long (same-group) spacings, as in the model.
    let ng =
        if cfg.bank_groups > 1 && cfg.banks.is_multiple_of(cfg.bank_groups) { cfg.bank_groups as usize } else { 1 };
    let long = |l: u32, s: Cycle| if ng > 1 && l as Cycle > s { l as Cycle } else { s };
    let ccd_l = long(cfg.t_ccd_l, cfg.t_ccd.max(1) as Cycle);
    let rrd_l = long(cfg.t_rrd_l, rrd);
    let wtr_l = long(cfg.t_wtr_l, wtr);
    let group_ccd = ccd_l > cfg.t_ccd.max(1) as Cycle;
    let bytes = trace.first().map_or(64, |q| q.bytes);
    let burst = bytes as f64 / cfg.bytes_per_cycle;
    let xfer = burst.ceil() as Cycle;
    let len = (cfg.t_ccd.max(1) as Cycle).max(xfer);
    let hi = cfg.write_queue.max(1) as usize;
    let lo = hi / 2;
    let cap = if cfg.frfcfs_cap == 0 { u32::MAX } else { cfg.frfcfs_cap };
    let fcfs = cfg.scheduler == DramScheduler::Fcfs;
    let mut ch: Vec<Chan> = (0..nch)
        .map(|c| Chan {
            banks: vec![Bank::default(); nb],
            rq: Vec::new(),
            wq: Vec::new(),
            acts: VecDeque::new(),
            bus_free: 0.0,
            last_wr_end: 0,
            last_rd_col: None,
            drain: false,
            next_ref: if refi > 0 { c as Cycle * refi / nch as Cycle + refi } else { Cycle::MAX },
            ref_pending: false,
            grp_next_col: vec![0; ng],
            grp_last_act: vec![None; ng],
            grp_wr_end: vec![0; ng],
        })
        .collect();
    let mut done = vec![0; trace.len()];
    let mut hits = 0u64;
    let mut i = 0;
    let mut t: Cycle = 0;
    loop {
        let idle = ch.iter().all(|c| c.rq.is_empty() && c.wq.is_empty() && !c.ref_pending);
        if idle {
            if i == trace.len() {
                break;
            }
            // Jump over idle time (to the next arrival or refresh), closing
            // the rows the page policy closes meanwhile.
            let next_ref = ch.iter().map(|c| c.next_ref).min().unwrap();
            let to = t.max((trace[i].t + half).min(next_ref));
            if cfg.page_policy != PagePolicy::Open {
                let idle_for = if cfg.page_policy == PagePolicy::Closed { 0 } else { cfg.page_timeout as Cycle };
                for b in ch.iter_mut().flat_map(|c| c.banks.iter_mut()) {
                    let close = b.next_pre.max(b.last_use + len + idle_for).max(t);
                    if b.open.is_some() && close < to {
                        b.open = None;
                        b.next_act = b.next_act.max(close + rp);
                    }
                }
            }
            t = to;
        }
        while i < trace.len() && trace[i].t + half <= t {
            let (c, b, row) = map.map(trace[i].addr);
            let p = Pend { id: i, bank: b % nb, row };
            if trace[i].write {
                ch[c].wq.push(p);
            } else {
                ch[c].rq.push(p);
            }
            i += 1;
        }
        for c in ch.iter_mut() {
            // Refresh: once due, no new activates or columns; precharge
            // every bank, then refresh for tRFC.
            if t >= c.next_ref {
                c.ref_pending = true;
            }
            if c.ref_pending {
                if let Some(b) = c.banks.iter_mut().find(|b| b.open.is_some() && t >= b.next_pre) {
                    b.open = None;
                    b.next_act = b.next_act.max(t + rp);
                    continue;
                }
                if c.banks.iter().all(|b| b.open.is_none() && t >= b.next_act) {
                    for b in c.banks.iter_mut() {
                        b.next_act = t + rfc;
                    }
                    c.ref_pending = false;
                    c.next_ref += refi;
                }
                continue;
            }
            // Write mode (as Ramulator's controller): entered at the high
            // watermark or when no read waits; left below the low watermark
            // once reads wait (or when no write is left).
            if !c.drain && !c.wq.is_empty() && (c.wq.len() >= hi || c.rq.is_empty()) {
                c.drain = true;
            } else if c.drain && (c.wq.is_empty() || (c.wq.len() < lo && !c.rq.is_empty())) {
                c.drain = false;
            }
            let use_w = c.drain;
            let issued = {
                let Chan {
                    banks,
                    rq,
                    wq,
                    acts,
                    bus_free,
                    last_wr_end,
                    last_rd_col,
                    grp_next_col,
                    grp_last_act,
                    grp_wr_end,
                    ..
                } = c;
                let q = if use_w { wq } else { rq };
                let write = use_w;
                // Data follows the column after CWL (writes) or tCAS.
                let dl = if write { cwl } else { cas };
                let col_ok = |t: Cycle, g: usize| {
                    if write {
                        last_rd_col.is_none_or(|r| t >= r + rtw)
                    } else {
                        t >= *last_wr_end + wtr && t >= grp_wr_end[g] + wtr_l
                    }
                };
                // Oldest request per bank (FCFS candidates).
                let oldest_of = |q: &[Pend], k: usize| q[..k].iter().all(|o| o.bank != q[k].bank);
                // 1) A ready row hit, oldest first.
                let mut pick = None;
                for k in 0..q.len() {
                    let p = q[k];
                    let b = &banks[p.bank];
                    let g = p.bank % ng;
                    if b.open != Some(p.row)
                        || t < b.next_col
                        || (group_ccd && t < grp_next_col[g])
                        || ((t + dl + 1) as f64) < *bus_free + 1e-9
                        || !col_ok(t, g)
                    {
                        continue;
                    }
                    if fcfs && !oldest_of(q, k) {
                        continue;
                    }
                    if b.streak >= cap && q[..k].iter().any(|o| o.bank == p.bank && o.row != p.row) {
                        continue;
                    }
                    pick = Some(k);
                    break;
                }
                let mut issued = false;
                if let Some(k) = pick {
                    let p = q.remove(k);
                    let g = p.bank % ng;
                    grp_next_col[g] = t + ccd_l;
                    let b = &mut banks[p.bank];
                    b.streak += 1;
                    b.next_col = t + len;
                    // Precharge: tRTP after a read column, tWR after the
                    // write data (assumed to follow the column at once).
                    let pre = if write { t + cwl + xfer + wr } else { t + rtp };
                    b.next_pre = b.next_pre.max(t + len).max(pre);
                    b.last_use = t;
                    let end = bus_free.max((t + dl) as f64) + burst;
                    *bus_free = end;
                    let end = (end - 1e-9).ceil() as Cycle;
                    if write {
                        *last_wr_end = end;
                        grp_wr_end[g] = end;
                    } else {
                        *last_rd_col = Some(t);
                        done[p.id] = end + half;
                    }
                    if b.streak > 1 {
                        hits += 1;
                    }
                    issued = true;
                }
                {
                    // 2) The row command of the oldest request that can
                    // progress (row and column commands have their own
                    // command buses, as in GDDR and HBM).
                    let mut row_cmd = false;
                    for k in 0..q.len() {
                        let p = q[k];
                        if fcfs && !oldest_of(q, k) {
                            continue;
                        }
                        let b = banks[p.bank];
                        match b.open {
                            Some(r) if r == p.row => {}
                            Some(r) => {
                                let pending_hit =
                                    !fcfs && b.streak < cap && q.iter().any(|o| o.bank == p.bank && o.row == r);
                                if !pending_hit && t >= b.next_pre {
                                    let b = &mut banks[p.bank];
                                    b.open = None;
                                    b.next_act = b.next_act.max(t + rp);
                                    row_cmd = true;
                                }
                            }
                            None => {
                                let rrd_ok = acts.back().is_none_or(|&a| t >= a + rrd)
                                    && grp_last_act[p.bank % ng].is_none_or(|a| t >= a + rrd_l);
                                let faw_ok = acts.len() < 4 || t >= acts[acts.len() - 4] + faw;
                                if t >= b.next_act && rrd_ok && faw_ok {
                                    let b = &mut banks[p.bank];
                                    *b = Bank {
                                        open: Some(p.row),
                                        act: t,
                                        next_act: b.next_act,
                                        next_pre: t + ras,
                                        next_col: t + rcd,
                                        last_use: t,
                                        streak: 0,
                                    };
                                    acts.push_back(t);
                                    grp_last_act[p.bank % ng] = Some(t);
                                    if acts.len() > 4 {
                                        acts.pop_front();
                                    }
                                    row_cmd = true;
                                }
                            }
                        }
                        if row_cmd {
                            break;
                        }
                    }
                    issued |= row_cmd;
                }
                issued
            };
            if issued {
                continue;
            }
            // 3) Page policy: close idle rows nobody waits for.
            if cfg.page_policy != PagePolicy::Open {
                let Chan { banks, rq, wq, .. } = c;
                for (bi, b) in banks.iter_mut().enumerate() {
                    let Some(r) = b.open else { continue };
                    let idle_for = if cfg.page_policy == PagePolicy::Closed { 0 } else { cfg.page_timeout as Cycle };
                    let wanted = rq.iter().chain(wq.iter()).any(|o| o.bank == bi && o.row == r);
                    if !wanted && t >= b.next_pre && t >= b.last_use + len + idle_for {
                        b.open = None;
                        b.next_act = b.next_act.max(t + rp);
                        let _ = b.act;
                        break;
                    }
                }
            }
        }
        t += 1;
    }
    (done, hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unif(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Pat {
        Random,
        Streams(u64),
    }

    /// `n` requests with Poisson arrivals at `rate` per cycle.
    pub(crate) fn trace(n: usize, rate: f64, pat: Pat, wfrac: f64, seed: u64) -> Vec<Req> {
        trace_b(n, rate, pat, wfrac, seed, 64)
    }

    /// As [`trace`], with `bytes`-sized requests.
    pub(crate) fn trace_b(n: usize, rate: f64, pat: Pat, wfrac: f64, seed: u64, bytes: u32) -> Vec<Req> {
        let mut r = Rng(seed | 1);
        let mut t = 0.0;
        let mut pos = [0u64; 16];
        for (k, p) in pos.iter_mut().enumerate() {
            *p = 0x1000_0000 + k as u64 * (256 << 20) + (r.next() % 4096) * 64;
        }
        (0..n)
            .map(|i| {
                t += -(1.0 - r.unif()).ln() / rate;
                let addr = match pat {
                    Pat::Random => (r.next() % (1 << 32)) & !(bytes as u64 - 1),
                    Pat::Streams(k) => {
                        let s = i % k as usize;
                        pos[s] += bytes as u64;
                        pos[s]
                    }
                };
                Req { t: t as Cycle, addr, write: r.unif() < wfrac, bytes }
            })
            .collect()
    }

    pub(crate) struct Res {
        pub avg: f64,
        pub bw: f64,
        pub hit: f64,
    }

    fn summarize(tr: &[Req], done: &[Cycle], hits: f64) -> Res {
        let reads: Vec<(Cycle, Cycle)> =
            tr.iter().zip(done).filter(|(q, _)| !q.write).map(|(q, &d)| (q.t, d)).collect();
        let avg = reads.iter().map(|&(t, d)| (d - t) as f64).sum::<f64>() / reads.len().max(1) as f64;
        let end = reads.iter().map(|r| r.1).max().unwrap_or(0).max(tr.last().unwrap().t);
        let bw = tr.iter().map(|q| q.bytes as f64).sum::<f64>() / (end - tr[0].t).max(1) as f64;
        Res { avg, bw, hit: hits }
    }

    /// The latency-returning model, requests submitted in arrival order
    /// (or in the order given by `order`).
    pub(crate) fn model(cfg: &DramConfig, tr: &[Req], order: Option<&[usize]>) -> Res {
        let mut d = Dram::new(cfg.clone());
        let mut done = vec![0; tr.len()];
        let ident: Vec<usize> = (0..tr.len()).collect();
        for &i in order.unwrap_or(&ident) {
            let q = tr[i];
            done[i] = d.access(q.addr, q.bytes, q.write, q.t);
        }
        let s = &d.stats;
        summarize(tr, &done, s.row_hits as f64 / (s.row_hits + s.row_misses + s.row_conflicts).max(1) as f64)
    }

    pub(crate) fn reference(cfg: &DramConfig, tr: &[Req]) -> Res {
        let (done, hits) = run(cfg, tr);
        summarize(tr, &done, hits as f64 / tr.len() as f64)
    }

    /// Submission order of a latency-returning simulator: arrival times
    /// perturbed by up to `skew` cycles.
    pub(crate) fn skewed(tr: &[Req], skew: u64, seed: u64) -> Vec<usize> {
        let mut r = Rng(seed | 1);
        let mut o: Vec<(Cycle, usize)> = tr.iter().enumerate().map(|(i, q)| (q.t + r.next() % (skew + 1), i)).collect();
        o.sort_unstable();
        o.into_iter().map(|x| x.1).collect()
    }

    /// Model vs reference with out-of-order submission (--ignored --nocapture).
    #[test]
    #[ignore]
    fn print_skew() {
        let cfg = DramConfig::default();
        for (pn, pat, rate) in [("random", Pat::Random, 0.5 * 4.0 / 90.0), ("4 streams", Pat::Streams(4), 0.5 / 8.0)] {
            let tr = trace(10_000, rate, pat, 0.0, 7);
            let r = reference(&cfg, &tr);
            for skew in [0, 20, 100, 400] {
                let m = model(&cfg, &tr, Some(&skewed(&tr, skew, 3)));
                println!(
                    "{pn:<10} skew {skew:4}: lat model {:7.1} ref {:7.1} ({:+5.1}%)",
                    m.avg,
                    r.avg,
                    (m.avg / r.avg - 1.0) * 100.0
                );
            }
        }
    }

    /// The DRAM of the `research-medium` GPU with one 32-byte burst per
    /// cycle and channel, so that the reference's one column command per
    /// cycle does not cap the bus below the model's.
    fn gpu_cfg() -> DramConfig {
        DramConfig { bytes_per_cycle: 32.0, ..crate::gpu::preset("research-medium").unwrap().dram }
    }

    /// Relative error of the model's mean read latency against the reference.
    fn lat_err(cfg: &DramConfig, tr: &[Req]) -> f64 {
        let (m, r) = (model(cfg, tr, None), reference(cfg, tr));
        m.avg / r.avg - 1.0
    }

    /// Reads only, CPU DRAM (DDR4-3200, FR-FCFS-Cap, timeout pages,
    /// refresh): random, 4 and 16 streams up to 75% of their capacity.
    #[test]
    fn model_matches_reference_on_reads() {
        let cfg = DramConfig::default();
        for (pat, cap) in [(Pat::Random, 4.0 / cfg.t_faw as f64), (Pat::Streams(4), 0.125), (Pat::Streams(16), 0.125)] {
            for u in [0.25, 0.5, 0.75] {
                let e = lat_err(&cfg, &trace(10_000, u * cap, pat, 0.0, 42));
                assert!(e.abs() < 0.08, "{pat:?} at {u}: latency error {:+.1}%", e * 100.0);
            }
        }
    }

    /// Every page policy, and strict FCFS below its (much lower) saturation.
    #[test]
    fn model_matches_reference_for_each_policy() {
        let base = DramConfig::default();
        for policy in [PagePolicy::Open, PagePolicy::Closed] {
            let cfg = DramConfig { page_policy: policy, ..base.clone() };
            for pat in [Pat::Random, Pat::Streams(4)] {
                let rate = if matches!(pat, Pat::Random) { 0.5 * 4.0 / 90.0 } else { 0.06 };
                let e = lat_err(&cfg, &trace(10_000, rate, pat, 0.0, 9));
                assert!(e.abs() < 0.08, "{policy:?} {pat:?}: latency error {:+.1}%", e * 100.0);
            }
        }
        let cfg = DramConfig { scheduler: DramScheduler::Fcfs, ..base };
        for (pat, rate) in [(Pat::Random, 0.03), (Pat::Streams(4), 0.03), (Pat::Streams(16), 0.03)] {
            let e = lat_err(&cfg, &trace(10_000, rate, pat, 0.0, 9));
            assert!(e.abs() < 0.12, "FCFS {pat:?}: latency error {:+.1}%", e * 100.0);
        }
    }

    /// GPU DRAM (8 channels, 32-byte sectors): streams up to 75% of the bus.
    #[test]
    fn model_matches_reference_on_gpu_streams() {
        let cfg = gpu_cfg();
        let peak = cfg.bytes_per_cycle * cfg.channels as f64 / 32.0;
        for u in [0.25, 0.5, 0.75] {
            let e = lat_err(&cfg, &trace_b(40_000, u * peak, Pat::Streams(8), 0.0, 5, 32));
            assert!(e.abs() < 0.08, "at {u}: latency error {:+.1}%", e * 100.0);
        }
    }

    /// A third of the requests are writes. The write queue, write mode and
    /// turnarounds are approximated (writes booked in arrival order cannot
    /// delay reads already answered), so the tolerance is wider.
    #[test]
    fn model_tracks_reference_with_writes() {
        let cfg = DramConfig::default();
        for (pat, cap) in [(Pat::Random, 4.0 / cfg.t_faw as f64), (Pat::Streams(4), 0.125)] {
            for u in [0.25, 0.5, 0.75] {
                let e = lat_err(&cfg, &trace(10_000, u * cap, pat, 0.33, 42));
                assert!(e.abs() < 0.2, "{pat:?} at {u}: latency error {:+.1}%", e * 100.0);
            }
        }
    }

    /// Bandwidth under overload (every request arrives within a short
    /// burst): the model sustains what the reference sustains.
    #[test]
    fn saturation_bandwidth_matches_reference() {
        let cfg = DramConfig::default();
        for (pat, rate) in [(Pat::Random, 0.2), (Pat::Streams(4), 0.5), (Pat::Streams(16), 0.5)] {
            let tr = trace(3000, rate, pat, 0.0, 21);
            let (m, r) = (model(&cfg, &tr, None), reference(&cfg, &tr));
            assert!((m.bw / r.bw - 1.0).abs() < 0.07, "{pat:?}: {:.2} vs {:.2} B/cycle", m.bw, r.bw);
        }
    }

    /// Requests submitted out of time order (as a latency-returning
    /// simulator does) give nearly the same latencies.
    #[test]
    fn out_of_order_submission_matches_reference() {
        let cfg = DramConfig::default();
        for (pat, rate) in [(Pat::Random, 0.5 * 4.0 / 90.0), (Pat::Streams(4), 0.06)] {
            let tr = trace(10_000, rate, pat, 0.0, 7);
            let r = reference(&cfg, &tr);
            let m = model(&cfg, &tr, Some(&skewed(&tr, 100, 3)));
            assert!((m.avg / r.avg - 1.0).abs() < 0.06, "{pat:?}: {:.1} vs {:.1}", m.avg, r.avg);
        }
    }

    /// JEDEC presets with bank groups (tCCD_L, tRRD_L, tWTR_L) behind a
    /// 3 GHz core: random accesses up to 60% of the activate rate, 4 and 16
    /// streams up to 75% of the bus, reads only and with a third of the
    /// requests writes. Closer to the activate limit the model is
    /// pessimistic: it books each activate when its request arrives, so it
    /// cannot slip a later request of another bank group into a tRRD_L gap
    /// as the reference's scheduler does (+8 to +17% at 75%, mostly after
    /// refreshes). Streams near the bus limit go the other way: once tRTP
    /// holds a row open after each read, the reference serves more queued
    /// hits ahead of a waiting conflict than the model, which answered the
    /// conflict when it arrived (-12% for 4 DDR4 streams at 75%).
    #[test]
    fn model_matches_reference_with_bank_groups() {
        for name in ["ddr4-3200", "ddr5-4800"] {
            let cfg = DramConfig::preset_named(name).unwrap().at_clock(3.0);
            let ch = cfg.channels as f64;
            // Capacity in requests per cycle: four activates per tFAW (and
            // one per tRRD_S) for random accesses, the bus for streams.
            let act = ch * (4.0 / cfg.t_faw as f64).min(1.0 / cfg.t_rrd as f64);
            let bus = ch * cfg.bytes_per_cycle / 64.0;
            for (pat, cap, top) in
                [(Pat::Random, act, 0.6), (Pat::Streams(4), bus, 0.75), (Pat::Streams(16), bus, 0.75)]
            {
                let tol_top = if matches!(pat, Pat::Streams(_)) { 0.15 } else { 0.1 };
                for (u, wf, tol) in [(0.25, 0.0, 0.1), (0.5, 0.0, 0.1), (top, 0.0, tol_top), (0.5, 0.33, 0.25)] {
                    let e = lat_err(&cfg, &trace(10_000, u * cap, pat, wf, 42));
                    assert!(e.abs() < tol, "{name} {pat:?} at {u} ({wf} writes): latency error {:+.1}%", e * 100.0);
                }
            }
        }
    }

    /// Model vs reference with bank groups (--ignored --nocapture).
    #[test]
    #[ignore]
    fn print_bank_groups() {
        for name in ["ddr4-3200", "ddr5-4800", "lpddr5-6400", "hbm2e"] {
            for groups in [true, false] {
                let mut cfg = DramConfig::preset_named(name).unwrap().at_clock(3.0);
                if !groups {
                    cfg.bank_groups = 1;
                }
                let ch = cfg.channels as f64;
                let act = ch * (4.0 / cfg.t_faw as f64).min(1.0 / cfg.t_rrd as f64);
                let bus = ch * cfg.bytes_per_cycle / 64.0;
                for (pat, cap) in [(Pat::Random, act), (Pat::Streams(4), bus), (Pat::Streams(16), bus)] {
                    for (u, wf) in [(0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (0.5, 0.33)] {
                        let tr = trace(10_000, u * cap, pat, wf, 42);
                        let (m, r) = (model(&cfg, &tr, None), reference(&cfg, &tr));
                        println!(
                            "{name:<12} bg {groups:<5} {pat:<12?} {u:.2} w{wf:.2}: lat {:7.1} vs {:7.1} ({:+5.1}%) bw {:5.2} vs {:5.2} hit {:.2} vs {:.2}",
                            m.avg, r.avg, (m.avg / r.avg - 1.0) * 100.0, m.bw, r.bw, m.hit, r.hit
                        );
                    }
                }
            }
        }
    }

    /// GPU-like DRAM (32-byte sectors, 8 channels) (--ignored --nocapture).
    #[test]
    #[ignore]
    fn print_gpu() {
        // One 32-byte burst per cycle and channel, so that the reference's
        // one column command per cycle does not cap the bus below the model's.
        let cfg = gpu_cfg();
        let peak = cfg.bytes_per_cycle * cfg.channels as f64 / 32.0;
        for (pn, pat, wf) in [
            ("8 streams", Pat::Streams(8), 0.0),
            ("8 streams 33%W", Pat::Streams(8), 0.33),
            ("random 33%W", Pat::Random, 0.33),
        ] {
            for u in [0.25, 0.5, 0.75, 0.9] {
                let u = if matches!(pat, Pat::Random) { u * 0.1 } else { u };
                let tr = trace_b(40_000, u * peak, pat, wf, 5, 32);
                let (m, r) = (model(&cfg, &tr, None), reference(&cfg, &tr));
                println!(
                    "{pn:<15} util {u:.2}: lat model {:7.1} ref {:7.1} ({:+5.1}%)  bw {:6.2} vs {:6.2}  hit {:.2} vs {:.2}",
                    m.avg,
                    r.avg,
                    (m.avg / r.avg - 1.0) * 100.0,
                    m.bw,
                    r.bw,
                    m.hit,
                    r.hit
                );
            }
        }
    }

    /// Table of model vs reference (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn print_comparison() {
        let base = DramConfig::default();
        // Capacity in requests per cycle: the bus for streams, tFAW (four
        // activates per window) for random accesses.
        let peak = base.bytes_per_cycle / 64.0;
        let act_bound = 4.0 / base.t_faw as f64;
        let only = std::env::var("DRAM_VARIANT").ok();
        let variants: Vec<(&str, DramConfig)> = vec![
            ("default", base.clone()),
            ("fcfs", DramConfig { scheduler: DramScheduler::Fcfs, ..base.clone() }),
            ("open", DramConfig { page_policy: PagePolicy::Open, ..base.clone() }),
            ("closed", DramConfig { page_policy: PagePolicy::Closed, ..base.clone() }),
            ("no-ref/ta", DramConfig { t_refi: 0, t_wtr: 0, t_rtw: 0, ..base.clone() }),
        ];
        for (vn, cfg) in &variants {
            if only.as_deref().is_some_and(|o| o != *vn) {
                continue;
            }
            println!("\n######## {vn}");
            for (pn, pat, wf) in [
                ("random", Pat::Random, 0.0),
                ("4 streams", Pat::Streams(4), 0.0),
                ("16 streams", Pat::Streams(16), 0.0),
                ("random 33%W", Pat::Random, 0.33),
                ("4 streams 33%W", Pat::Streams(4), 0.33),
            ] {
                for u in [0.1, 0.25, 0.5, 0.75, 0.9] {
                    let cap = if matches!(pat, Pat::Random) { act_bound } else { peak };
                    let tr = trace(10_000, u * cap, pat, wf, 42);
                    let (m, r) = (model(cfg, &tr, None), reference(cfg, &tr));
                    println!(
                        "{pn:<15} util {u:.2}: lat model {:7.1} ref {:7.1} ({:+5.1}%)  bw {:5.2} vs {:5.2} ({:+5.1}%)  hit {:.2} vs {:.2}",
                        m.avg,
                        r.avg,
                        (m.avg / r.avg - 1.0) * 100.0,
                        m.bw,
                        r.bw,
                        (m.bw / r.bw - 1.0) * 100.0,
                        m.hit,
                        r.hit
                    );
                }
            }
        }
    }
}
