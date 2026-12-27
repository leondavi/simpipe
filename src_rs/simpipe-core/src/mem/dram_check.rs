//! DRAM timing checker (tests only).
//!
//! With [`Dram::log`] enabled, the controller records every command it
//! books: activates, column commands with the end of their data on the bus,
//! and the activates a join extension moves. [`check`] rebuilds the command
//! stream of every bank and channel from that log, in time order, and
//! verifies it against the device rules: tRCD, tRC, tRRD (tRRD_L), tFAW,
//! tCCD per bank, tCCD_L per bank group, tRTW, tWTR (tWTR_L) and tWR against
//! the actual end of write data, tRTP, the precharge before each refresh,
//! no activate during a refresh, and that every column finds its row open.
//!
//! Requests are booked out of time order and answered when booked, which
//! leaves two effects, reported apart as `approx`: a join extension moves
//! the activates of younger epochs whose columns were already answered (see
//! `Dram::join`), and a read booked before a write keeps its slot where the
//! bus delays that write's data into the read's tWTR (see `Dram::col_slot`).

use std::collections::BTreeMap;

use super::*;

/// A command booked by the controller.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Cmd {
    /// Activate of `row` in global bank `bank` at `at`.
    Act { bank: usize, at: Cycle, row: u64 },
    /// A row kept open by a timing reset (`reset_timing_at`): open from
    /// `at`, with no activate of its own.
    Open { bank: usize, at: Cycle, row: u64 },
    /// Column command at `at` to `row`, its data off the bus at `done`
    /// (`burst`: CL or CWL plus the burst after the column, when the bus
    /// does not delay it), in the epoch whose activate was at `act` when it
    /// was booked.
    Col { bank: usize, at: Cycle, done: Cycle, burst: Cycle, write: bool, row: u64, act: Cycle },
    /// A join extension moved the activate of `bank` at `from` to `to`.
    Move { bank: usize, from: Cycle, to: Cycle },
}

/// Violations found, by rule: count and first example.
#[derive(Default, Debug)]
pub(crate) struct Report {
    /// Rules the device forbids.
    pub hard: BTreeMap<&'static str, (u64, String)>,
    /// Effects of a join extension moving activates (documented
    /// approximation of the latency-returning model).
    pub approx: BTreeMap<&'static str, (u64, String)>,
    pub columns: u64,
    pub moves: u64,
}

impl Report {
    fn hard(&mut self, k: &'static str, msg: impl FnOnce() -> String) {
        let e = self.hard.entry(k).or_insert((0, String::new()));
        if e.0 == 0 {
            e.1 = msg();
        }
        e.0 += 1;
    }
    fn approx(&mut self, k: &'static str, msg: impl FnOnce() -> String) {
        let e = self.approx.entry(k).or_insert((0, String::new()));
        if e.0 == 0 {
            e.1 = msg();
        }
        e.0 += 1;
    }
    /// Hard violations, one line per rule.
    pub fn hard_summary(&self) -> String {
        self.hard.iter().map(|(k, (n, ex))| format!("{k} x{n}: {ex}\n")).collect()
    }
}

/// An activate as rebuilt: cycle, row, moved by a join extension, kept
/// open by a reset (no command).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Act {
    at: Cycle,
    row: u64,
    moved: bool,
    kept: bool,
}

#[derive(Clone, Copy)]
struct Col {
    at: Cycle,
    done: Cycle,
    burst: Cycle,
    write: bool,
    row: u64,
    act: Cycle,
}

/// Check the commands logged by `d` (see the module documentation).
pub(crate) fn check(d: &Dram) -> Report {
    let tm = d.tm;
    let banks = d.cfg.banks.max(1) as usize;
    let nb = d.banks.len();
    let mut rep = Report::default();
    let mut acts: Vec<Vec<Act>> = vec![Vec::new(); nb];
    let mut cols: Vec<Vec<Col>> = vec![Vec::new(); nb];
    for &cmd in d.log.as_deref().unwrap_or(&[]) {
        match cmd {
            Cmd::Act { bank, at, row } => acts[bank].push(Act { at, row, moved: false, kept: false }),
            Cmd::Open { bank, at, row } => acts[bank].push(Act { at, row, moved: false, kept: true }),
            Cmd::Col { bank, at, done, burst, write, row, act } => {
                rep.columns += 1;
                cols[bank].push(Col { at, done, burst, write, row, act })
            }
            Cmd::Move { bank, from, to } => {
                rep.moves += 1;
                match acts[bank].iter_mut().rev().find(|a| a.at == from) {
                    Some(a) => {
                        a.at = to;
                        a.moved = true;
                    }
                    None => rep.hard("moved activate not booked", || format!("bank {bank} from {from}")),
                }
            }
        }
    }
    let pre_of = |c: &Col| if c.write { c.done + tm.wr } else { c.at + tm.rtp };
    for b in 0..nb {
        let mut a = std::mem::take(&mut acts[b]);
        a.sort();
        for w in a.windows(2) {
            if w[1].at < w[0].at + tm.ras + tm.rp {
                if w[0].moved || w[1].moved {
                    rep.approx("tRC (moved activate)", || format!("bank {b}: act {} then {}", w[0].at, w[1].at));
                } else {
                    rep.hard("tRC", || format!("bank {b}: act {} then act {}", w[0].at, w[1].at));
                }
            }
        }
        let mut cs = cols[b].clone();
        cs.sort_by_key(|c| c.at);
        for w in cs.windows(2) {
            if w[1].at < w[0].at + tm.ccd {
                rep.hard("tCCD (bank)", || format!("bank {b}: col {} then {}", w[0].at, w[1].at));
            }
        }
        for col in &cs {
            let c = col.at;
            if c < col.act + tm.rcd {
                rep.hard("tRCD", || format!("bank {b}: act {} col {c}", col.act));
            }
            if !a.iter().any(|x| x.at == col.act && x.row == col.row) {
                rep.approx("column before its moved activate", || format!("bank {b}: col {c} epoch act {}", col.act));
                continue;
            }
            let i = a.partition_point(|x| x.at <= c);
            let open = a[i - 1];
            if open.at != col.act {
                if open.moved {
                    rep.approx("column after a moved activate", || format!("bank {b}: col {c} act {}", open.at));
                } else {
                    rep.hard("column of a closed row", || {
                        format!(
                            "bank {b}: col {c} of epoch act {} row {}, act {} row {} between",
                            col.act, col.row, open.at, open.row
                        )
                    });
                }
            }
            if let Some(next) = a.get(i) {
                if pre_of(col) + tm.rp > next.at && (next.moved || open.moved) {
                    rep.approx("precharge and a moved activate", || {
                        format!("bank {b}: col {c} (write {}) then act {}", col.write, next.at)
                    });
                } else if pre_of(col) + tm.rp > next.at {
                    let k = if col.write { "tWR" } else { "tRTP" };
                    rep.hard(k, || {
                        format!("bank {b}: col {c} (write {}, data end {}) then act {}", col.write, col.done, next.at)
                    });
                }
            }
            if tm.refi > 0 {
                let lim = d.refresh_limit(b / banks, col.act);
                if pre_of(col) > lim {
                    rep.hard("open across a refresh", || {
                        format!("bank {b}: act {} col {c} precharge {} limit {lim}", col.act, pre_of(col))
                    });
                }
            }
        }
        acts[b] = a;
    }
    for ch in 0..d.chans.len() {
        let mut ca: Vec<(Cycle, usize, bool)> = Vec::new();
        let mut rd: Vec<(Cycle, usize)> = Vec::new();
        // Writes: column, end of data, end of data when not delayed, group.
        let mut wr: Vec<(Cycle, Cycle, Cycle, usize)> = Vec::new();
        for b in ch * banks..(ch + 1) * banks {
            let g = d.group(b);
            ca.extend(acts[b].iter().filter(|x| !x.kept).map(|x| (x.at, g, x.moved)));
            for c in &cols[b] {
                if c.write {
                    wr.push((c.at, c.done, c.done.min(c.burst), g));
                } else {
                    rd.push((c.at, g));
                }
            }
        }
        ca.sort();
        for w in ca.windows(2) {
            if w[1].0 < w[0].0 + tm.rrd {
                if w[0].2 || w[1].2 {
                    rep.approx("tRRD (moved activate)", || format!("ch {ch}: act {} then {}", w[0].0, w[1].0));
                } else {
                    rep.hard("tRRD", || format!("ch {ch}: act {} then {}", w[0].0, w[1].0));
                }
            }
        }
        for w in ca.windows(5) {
            if w[4].0 < w[0].0 + tm.faw {
                if w.iter().any(|x| x.2) {
                    rep.approx("tFAW (moved activate)", || {
                        format!("ch {ch}: {:?}", w.iter().map(|x| x.0).collect::<Vec<_>>())
                    });
                } else {
                    rep.hard("tFAW", || format!("ch {ch}: acts {:?}", w.iter().map(|x| x.0).collect::<Vec<_>>()));
                }
            }
        }
        if tm.bg > 1 {
            for g in 0..tm.bg {
                let v: Vec<(Cycle, bool)> = ca.iter().filter(|x| x.1 == g).map(|x| (x.0, x.2)).collect();
                for w in v.windows(2) {
                    if w[1].0 < w[0].0 + tm.rrd_l {
                        if w[0].1 || w[1].1 {
                            rep.approx("tRRD_L (moved activate)", || {
                                format!("ch {ch} g {g}: {} then {}", w[0].0, w[1].0)
                            });
                        } else {
                            rep.hard("tRRD_L", || format!("ch {ch} g {g}: {} then {}", w[0].0, w[1].0));
                        }
                    }
                }
            }
            let mut v: Vec<(usize, Cycle)> =
                rd.iter().map(|x| (x.1, x.0)).chain(wr.iter().map(|x| (x.3, x.0))).collect();
            v.sort();
            for w in v.windows(2) {
                if w[0].0 == w[1].0 && w[1].1 < w[0].1 + tm.ccd_l {
                    rep.hard("tCCD_L", || format!("ch {ch} g {}: col {} then {}", w[0].0, w[0].1, w[1].1));
                }
            }
        }
        if tm.refi > 0 {
            let ph = d.refresh_phase(ch);
            for &(x, _, moved) in &ca {
                if x >= ph + tm.refi {
                    let r = ph + (x - ph) / tm.refi * tm.refi;
                    if x < r + tm.rfc {
                        if moved {
                            rep.approx("activate in a refresh (moved)", || format!("ch {ch}: act {x} refresh {r}"));
                        } else {
                            rep.hard("activate in a refresh", || format!("ch {ch}: act {x} refresh {r}"));
                        }
                    }
                }
            }
        }
        rd.sort();
        wr.sort();
        // tRTW: the first write column at or after each read column.
        for &(r, _) in &rd {
            let i = wr.partition_point(|x| x.0 < r);
            if let Some(&(w, ..)) = wr.get(i) {
                if w < r + tm.rtw {
                    rep.hard("tRTW", || format!("ch {ch}: read {r} write {w}"));
                }
            }
        }
        // tWTR: every read after the end of the data of the writes whose
        // columns came before it (tWTR_L for those of its group). Against
        // data the bus delayed, a read booked before the write keeps its
        // slot (it was answered): reported apart.
        let maxima = |wr: &mut dyn Iterator<Item = &(Cycle, Cycle, Cycle, usize)>| {
            let (mut a, mut n) = (0, 0);
            wr.map(|&(c, dn, nominal, _)| {
                a = a.max(dn);
                n = n.max(nominal);
                (c, a, n)
            })
            .collect::<Vec<_>>()
        };
        let run = maxima(&mut wr.iter());
        let run_g: Vec<_> = (0..tm.bg).map(|g| maxima(&mut wr.iter().filter(|w| w.3 == g))).collect();
        let mut wtr_check =
            |run: &[(Cycle, Cycle, Cycle)], r: Cycle, wtr: Cycle, hard: &'static str, apart: &'static str| {
                let i = run.partition_point(|x| x.0 < r);
                if i == 0 {
                    return;
                }
                let (_, actual, nominal) = run[i - 1];
                if r < nominal + wtr {
                    rep.hard(hard, || format!("ch {ch}: read {r} after write data ending {nominal}"));
                } else if r < actual + wtr {
                    rep.approx(apart, || format!("ch {ch}: read {r} after write data the bus delayed to {actual}"));
                }
            };
        for &(r, g) in &rd {
            wtr_check(&run, r, tm.wtr, "tWTR", "tWTR (write data delayed, read booked first)");
            if tm.wtr_l > tm.wtr {
                wtr_check(&run_g[g], r, tm.wtr_l, "tWTR_L", "tWTR_L (write data delayed, read booked first)");
            }
        }
    }
    rep
}

// ------------------------------------------------------------- drivers

pub(crate) struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Rq {
    pub t: Cycle,
    pub a: Addr,
    pub w: bool,
}

/// `n` requests about `gap` cycles apart: random lines (`kind` 0), eight
/// sequential streams (1) or a few rows of a few banks (2), `wfrac` percent
/// of them writes.
pub(crate) fn gen(n: usize, gap: u64, kind: u32, wfrac: u32, seed: u64) -> Vec<Rq> {
    let mut r = Rng(seed | 1);
    let mut t = 0;
    let mut pos: Vec<u64> = (0..8u64).map(|k| k << 28).collect();
    (0..n)
        .map(|i| {
            t += r.next() % (2 * gap + 1);
            let a = match kind {
                0 => (r.next() % (1 << 30)) & !63,
                1 => {
                    let s = i % 8;
                    pos[s] += 64;
                    pos[s]
                }
                _ => ((r.next() % 64) << 13) | ((r.next() % 32) << 6),
            };
            Rq { t, a, w: (r.next() % 100) < wfrac as u64 }
        })
        .collect()
}

/// Submit `tr` (`bytes` each) to a controller with the log on, in an order
/// perturbed by up to `skew` cycles, keeping the floor at the earliest
/// arrival still to come as `MemSystem` does. Writes go through
/// [`Dram::write`] (`use_write`) or [`Dram::access`]. Returns the
/// controller and each request's completion.
pub(crate) fn drive(
    cfg: &DramConfig,
    tr: &[Rq],
    bytes: u32,
    skew: u64,
    seed: u64,
    use_write: bool,
) -> (Dram, Vec<Cycle>) {
    let mut r = Rng(seed | 1);
    let mut o: Vec<(Cycle, usize)> = tr.iter().enumerate().map(|(i, q)| (q.t + r.next() % (skew + 1), i)).collect();
    o.sort_unstable();
    let mut suffix_min = vec![Cycle::MAX; o.len() + 1];
    for k in (0..o.len()).rev() {
        suffix_min[k] = suffix_min[k + 1].min(tr[o[k].1].t);
    }
    let mut d = Dram::new(cfg.clone());
    d.log = Some(Vec::new());
    let mut done = vec![0; tr.len()];
    for (k, &(_, i)) in o.iter().enumerate() {
        if suffix_min[k] > d.floor {
            d.floor = suffix_min[k];
        }
        let q = tr[i];
        done[i] = if q.w && use_write { d.write(q.a, bytes, q.t) } else { d.access(q.a, bytes, q.w, q.t) };
    }
    d.drain_writes(tr.last().map_or(0, |q| q.t));
    (d, done)
}

/// Controller configurations to check, with their request size: the
/// default and each page policy and scheduler, every DRAM preset at a
/// 3 GHz core clock, and the GPU presets.
pub(crate) fn cfgs() -> Vec<(String, DramConfig, u32)> {
    let mut v = vec![
        ("default".to_string(), DramConfig::default(), 64),
        ("default-open".into(), DramConfig { page_policy: PagePolicy::Open, ..DramConfig::default() }, 64),
        ("default-closed".into(), DramConfig { page_policy: PagePolicy::Closed, ..DramConfig::default() }, 64),
        ("default-fcfs".into(), DramConfig { scheduler: DramScheduler::Fcfs, ..DramConfig::default() }, 64),
    ];
    for p in crate::mem::DRAM_PRESET_NAMES.iter().filter(|&&p| p != "custom") {
        v.push((format!("{p}@3GHz"), DramConfig::preset_named(p).expect("preset").at_clock(3.0), 64));
    }
    for g in crate::gpu::PRESETS {
        let c = crate::gpu::preset(g).expect("preset");
        v.push((format!("gpu-{g}"), c.dram.at_clock(c.clock_ghz), 32));
    }
    v
}

#[test]
fn timing_checker_finds_no_violation_under_load() {
    // Random, streaming and row-conflict traffic, read-only to write-heavy,
    // from idle to far beyond the bandwidth, submitted in time order and
    // far out of it.
    let n = if cfg!(debug_assertions) { 600 } else { 3000 };
    let mut bad = String::new();
    let mut approx = BTreeMap::<&str, u64>::new();
    let mut columns = 0u64;
    for (name, cfg, bytes) in cfgs() {
        for kind in 0..3 {
            for (gap, wf) in [(2u64, 0u32), (2, 30), (20, 30), (200, 50)] {
                for skew in [0u64, 300, 20_000] {
                    for use_write in [false, true] {
                        let tr = gen(n, gap, kind, wf, 11 + kind as u64 * 7 + gap);
                        let (d, done) = drive(&cfg, &tr, bytes, skew, 5, use_write);
                        for (q, &dn) in tr.iter().zip(&done) {
                            assert!(dn >= q.t, "{name}: a request completes before it is made");
                        }
                        let rep = check(&d);
                        let st = &d.stats;
                        assert_eq!(rep.columns, tr.len() as u64, "{name}: a request was lost");
                        assert_eq!(st.row_hits + st.row_misses + st.row_conflicts, rep.columns, "{name}");
                        assert_eq!(st.reads + st.writes, tr.len() as u64, "{name}");
                        if !rep.hard.is_empty() {
                            bad += &format!(
                                "{name} kind {kind} gap {gap} writes {wf}% skew {skew} posted {use_write}:\n{}",
                                rep.hard_summary()
                            );
                        }
                        for (k, (n, _)) in &rep.approx {
                            *approx.entry(k).or_default() += n;
                        }
                        columns += rep.columns;
                    }
                }
            }
        }
    }
    println!("{columns} columns; reported apart: {approx:?}");
    assert!(bad.is_empty(), "{bad}");
}

/// A request to a row that is open when it arrives is a row hit, also
/// while its bank is booked far ahead for later arrivals (the idle-stretch
/// service is for requests that need an activate).
#[test]
fn a_row_open_at_arrival_is_a_hit_while_the_bank_is_booked_far_ahead() {
    let cfg = DramConfig { t_refi: 0, ..DramConfig::default() };
    let mut d = Dram::new(cfg.clone());
    d.log = Some(Vec::new());
    let row = cfg.row_bytes as u64;
    let b0 = d.map(0).1;
    let other = (1..).map(|k: u64| k * row).find(|&a| d.map(a).1 == b0).unwrap();
    let same = (1..).map(|k: u64| k * 64).find(|&a| d.map(a) == d.map(0)).unwrap();
    d.access(0, 64, false, 0);
    // A later arrival simulated first books the bank far ahead.
    d.access(other, 64, false, 10_000);
    let (hits, acts) = (d.stats.row_hits, d.log.as_ref().unwrap().len());
    let t = d.access(same, 64, false, 100);
    // Alone it would be a hit: overhead + tCAS + the burst.
    let mut e = Dram::new(cfg.clone());
    e.access(0, 64, false, 0);
    let alone = e.access(same, 64, false, 100);
    assert_eq!(d.stats.row_hits, hits + 1, "a row hit");
    assert_eq!(t, alone, "the latency of a row hit");
    let new_acts = d.log.as_ref().unwrap()[acts..].iter().filter(|c| matches!(c, Cmd::Act { .. })).count();
    assert_eq!(new_acts, 0, "no activate");
    assert!(check(&d).hard.is_empty());
}

/// Write data the bus delays past CWL plus the burst still keeps tWR
/// before the next activate of its bank, and tWTR before the reads booked
/// after it.
#[test]
fn write_data_delayed_by_the_bus_keeps_twr_and_twtr() {
    // Eight streams of writes and reads on one channel, far beyond its
    // bandwidth: bursts queue on the bus.
    let cfg = DramConfig::preset_named("ddr4-3200").unwrap().at_clock(3.0);
    let tr = gen(4000, 1, 1, 50, 3);
    let (d, _) = drive(&cfg, &tr, 64, 300, 9, false);
    let slipped = d
        .log
        .as_ref()
        .unwrap()
        .iter()
        .filter(|c| matches!(c, Cmd::Col { write: true, at, done, .. } if *done > at + d.tm.cwl + 8))
        .count();
    assert!(slipped > 100, "the bus delays write data ({slipped})");
    let rep = check(&d);
    assert!(rep.hard.is_empty(), "{}", rep.hard_summary());
}

/// Read bandwidth of `streams` sequential streams of `bytes`-sized requests
/// offered at twice the peak, as a fraction of the peak.
pub(crate) fn stream_share(cfg: &DramConfig, streams: u64, bytes: u32) -> f64 {
    let mut d = Dram::new(cfg.clone());
    let peak = cfg.bytes_per_cycle * cfg.channels as f64;
    let n = 40_000u64;
    let mut pos: Vec<u64> = (0..streams).map(|s| s << 26).collect();
    let mut last = 0;
    for i in 0..n {
        let s = (i % streams) as usize;
        let a = pos[s];
        pos[s] += bytes as u64;
        let t = (i as f64 * bytes as f64 / (2.0 * peak)) as Cycle;
        d.floor = t;
        last = last.max(d.access(a, bytes, false, t));
    }
    (n * bytes as u64) as f64 / last as f64 / peak
}

/// The GPU presets' DRAM serves sequential 32-byte sector streams at most
/// of its bus, measured at twice the peak offered load. (Offered at a fixed
/// eight requests per cycle, which is a quarter of `research-large`'s
/// 32-channel peak, the streams looked capped at 22% of it.) No bank
/// groups are needed: the per-bank `t_ccd` of four cycles spaces only the
/// columns of one bank, and the 2 KiB rows of consecutive chunks rotate
/// through the banks.
#[test]
fn gpu_sector_streams_use_most_of_the_bus() {
    for g in crate::gpu::PRESETS {
        let c = crate::gpu::preset(g).unwrap();
        let cfg = c.dram.at_clock(c.clock_ghz);
        let ch = cfg.channels as u64;
        let (one, four) = (stream_share(&cfg, ch, 32), stream_share(&cfg, 4 * ch, 32));
        println!("{g:<16} 32 B streams: 1/channel {:5.1}%, 4/channel {:5.1}%", 100.0 * one, 100.0 * four);
        assert!(one > 0.75 && four > 0.5, "{g}: {one:.2} and {four:.2} of the peak");
        assert!(four <= 1.0 + 1e-9 && one <= 1.0 + 1e-9, "{g}: above the peak");
    }
}

/// The commands of simulated programs keep every timing rule: CPU presets
/// on streaming, stencil and multithreaded programs, each JEDEC DRAM
/// preset, and stress configurations (tiny MSHRs, a short write queue,
/// open and closed pages, FCFS).
#[test]
fn timing_checker_finds_no_violation_in_simulated_programs() {
    use crate::sim::{Program, Simulation};
    const BIN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin");
    let insts = if cfg!(debug_assertions) { 40_000 } else { 300_000 };
    type Run = (&'static str, &'static str, Vec<(&'static str, &'static str)>);
    let mut runs: Vec<Run> = Vec::new();
    for p in ["ooo-medium", "ooo-large", "inorder-scalar"] {
        for prog in ["mem-stream", "loop-stencil2d", "mem-chase"] {
            runs.push((p, prog, vec![]));
        }
    }
    for d in crate::mem::DRAM_PRESET_NAMES.iter().filter(|&&d| d != "custom") {
        runs.push(("ooo-medium", "mem-stream", vec![("mem.dram.preset", d)]));
        runs.push(("ooo-large", "loop-stencil2d", vec![("mem.dram.preset", d), ("mem.dram.write_queue", "4")]));
    }
    runs.push(("ooo-large", "mt-psum", vec![("cores", "4")]));
    runs.push(("ooo-large", "par-stream", vec![("cores", "4"), ("mem.l2.mshrs", "1"), ("mem.l3.mshrs", "2")]));
    runs.push(("ooo-medium", "mem-stream", vec![("mem.dram.page_policy", "open"), ("mem.dram.write_queue", "2")]));
    runs.push(("ooo-medium", "loop-stencil2d", vec![("mem.dram.page_policy", "closed")]));
    runs.push(("ooo-medium", "mem-stream", vec![("mem.dram.scheduler", "fcfs"), ("mem.l1d.mshrs", "1")]));
    let mut bad = String::new();
    for (preset, prog, set) in runs {
        let mut cfg = crate::config::preset(preset).unwrap();
        cfg.sim.max_insts = insts;
        for (k, v) in &set {
            cfg.set(k, v).unwrap();
        }
        let p = Program::from_file(&format!("{BIN}/riscv/{prog}")).unwrap();
        let mut sim = Simulation::new(cfg, &p, &[prog.to_string()]).unwrap();
        sim.mem.dram.log = Some(Vec::new());
        sim.run().unwrap();
        let rep = check(&sim.mem.dram);
        assert!(rep.columns > 0 || prog == "mem-chase", "{preset} {prog} {set:?}: no DRAM traffic");
        if !rep.hard.is_empty() {
            bad += &format!("{preset} {prog} {set:?}:\n{}", rep.hard_summary());
        }
    }
    assert!(bad.is_empty(), "{bad}");
}

/// A bank whose only remembered epoch was booked far ahead for a later
/// arrival serves an earlier request in the idle time before that epoch
/// (it waited for it: with few MSHRs, such waits booked ever further ahead
/// until runs stalled for millions of cycles).
#[test]
fn a_bank_booked_far_ahead_serves_earlier_requests_before_its_bookings() {
    let cfg = DramConfig { t_refi: 0, ..DramConfig::default() };
    let mut d = Dram::new(cfg.clone());
    d.log = Some(Vec::new());
    let row = cfg.row_bytes as u64;
    let b0 = d.map(0).1;
    let other = (1..).map(|k: u64| k * row).find(|&a| d.map(a).1 == b0).unwrap();
    d.access(other, 64, false, 100_000);
    let t = d.access(0, 64, false, 100);
    let mut e = Dram::new(cfg);
    let alone = e.access(0, 64, false, 100);
    assert_eq!(t, alone, "served as on an idle bank");
    assert!(check(&d).hard.is_empty());
}
