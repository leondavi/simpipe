//! Latency-returning DRAM controller model.
//!
//! A read made at cycle `t` returns the cycle its data is back, so the model
//! cannot keep requests in a queue and pick among them later as an
//! event-driven controller does. It keeps, per bank, the *row epochs* it has
//! booked instead: an epoch is one activation of a row, from its activate
//! (ACT) to its precharge (PRE), with the column commands served while the row
//! was open. Requests are placed against those epochs:
//!
//! * **FR-FCFS** (first-ready, first-come first-served): a request to a row
//!   that is open, or booked to open, when it arrives joins that epoch even
//!   when an older request to another row of the bank waits behind it, as a
//!   row-hit-first scheduler serves queued hits before the conflict. When the
//!   join needs the row open longer, the younger epochs of the bank move
//!   later. At most `frfcfs_cap` requests may overtake a waiting conflict this
//!   way (FR-FCFS-Cap), so a stream cannot starve another row.
//! * A request to another row opens a new epoch after the bank's newest one:
//!   precharge once tRAS and the last column allow it, then tRP, then an
//!   activate that meets tRRD and tFAW against the channel's activates (kept
//!   in time order, so out-of-order bookings are checked exactly), then tRCD.
//! * Column commands of a bank are spaced by `max(tCCD, burst)` with a
//!   per-bank reservation calendar, and data bursts share the channel bus.
//! * Page policy: `open` keeps a row open until a conflict needs the bank,
//!   `closed` precharges after the last queued column, `timeout` precharges a
//!   row idle for `page_timeout` cycles.
//! * Refresh: all-bank refresh every tREFI for tRFC cycles, staggered across
//!   channels. Rows are closed before each refresh and no activate is issued
//!   during one.
//! * Read/write turnaround: a read column waits tWTR after the data of a
//!   write (or of a whole write-drain batch); a write column waits tRTW after
//!   a read column.
//! * Writes are posted into a per-channel write queue and drained in
//!   row-sorted batches between a high and a low watermark; a write to the
//!   open row of an idle bank is issued at once.
//!
//! All timing parameters are in core cycles.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::calendar::Calendar;
use crate::types::{Addr, Cycle};

/// Order in which a bank serves requests to different rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DramScheduler {
    /// Strict arrival order per bank: a request never overtakes an older one
    /// to another row of its bank.
    Fcfs,
    /// Row hits first (FR-FCFS-Cap, see `frfcfs_cap`).
    #[default]
    FrFcfs,
}

/// When an open row is precharged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PagePolicy {
    /// Keep the row open until a request to another row needs the bank.
    Open,
    /// Precharge right after the last column access that was queued for the
    /// row (auto-precharge).
    Closed,
    /// Precharge once the row has been idle for `page_timeout` cycles.
    #[default]
    Timeout,
}

/// How a physical address selects a channel, a bank and a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DramMapping {
    /// Channel from the address bits just above `interleave_bytes`, then
    /// row-sized groups of each channel rotate through the banks.
    Linear,
    /// As `linear`, with the bank offset by a hash of all row bits, so that
    /// arrays a large power of two apart do not share banks.
    BankHash,
    /// As `bank_hash`, and the channel is also offset by a hash of all bits
    /// above the column, so that power-of-two strides spread over every
    /// channel.
    #[default]
    Wide,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DramConfig {
    /// Column access (row hit) latency in core cycles.
    pub t_cas: u32,
    /// Row activate latency in core cycles.
    pub t_rcd: u32,
    /// Precharge latency in core cycles.
    pub t_rp: u32,
    /// Minimum time a row stays open after activation (activate -> precharge).
    pub t_ras: u32,
    /// Minimum spacing of activates to different banks of a channel.
    pub t_rrd: u32,
    /// Window in which at most four activates may be issued per channel.
    pub t_faw: u32,
    /// Minimum spacing of column commands to the same bank.
    pub t_ccd: u32,
    /// Write-to-read turnaround: a read column command waits this long after
    /// the end of write data on its channel.
    pub t_wtr: u32,
    /// Read-to-write turnaround: a write column command waits this long after
    /// a read column command on its channel.
    pub t_rtw: u32,
    /// Refresh interval (all-bank refresh per channel); 0 disables refresh.
    pub t_refi: u32,
    /// Refresh cycle time: the channel's banks are unavailable this long at
    /// every refresh.
    pub t_rfc: u32,
    pub banks: u32,
    pub row_bytes: u32,
    /// Data bandwidth of *each channel* in bytes per core cycle.
    pub bytes_per_cycle: f64,
    pub channels: u32,
    /// Address interleaving granularity across channels (bytes).
    pub interleave_bytes: u32,
    /// Address to channel/bank/row mapping.
    pub mapping: DramMapping,
    /// Fixed controller + interconnect overhead in cycles (split request/response).
    pub overhead: u32,
    /// Write-queue high watermark *per channel*: posted writes are buffered
    /// and, once a channel holds this many, drained in a row-sorted burst down
    /// to half of it. Writes that hit an open row of an idle bank are issued
    /// right away (opportunistic drain).
    pub write_queue: u32,
    /// Request scheduling within a bank.
    pub scheduler: DramScheduler,
    /// FR-FCFS-Cap: at most this many row hits overtake an older request to
    /// another row of the same bank (0 = no cap).
    pub frfcfs_cap: u32,
    /// Row-buffer management.
    pub page_policy: PagePolicy,
    /// Idle cycles after which a row is closed (`page_policy = "timeout"`).
    pub page_timeout: u32,
}

impl Default for DramConfig {
    fn default() -> Self {
        // DDR4-3200 (22-22-22, x8 8 Gb devices), one 64-bit channel, behind a
        // 3 GHz core: 1 tCK = 0.625 ns = 1.875 core cycles.
        DramConfig {
            t_cas: 42,
            t_rcd: 42,
            t_rp: 42,
            t_ras: 96,
            t_rrd: 15,
            t_faw: 90,
            t_ccd: 8,
            // tWTR_L = 7.5 ns; tRTW = CL - CWL + BL/2 + 2 = 12 tCK.
            t_wtr: 22,
            t_rtw: 22,
            // tREFI = 7.8 us, tRFC = 350 ns (8 Gb).
            t_refi: 23_400,
            t_rfc: 1050,
            banks: 16,
            row_bytes: 8192,
            bytes_per_cycle: 8.0,
            channels: 1,
            interleave_bytes: 256,
            mapping: DramMapping::Wide,
            overhead: 30,
            write_queue: 32,
            scheduler: DramScheduler::FrFcfs,
            frfcfs_cap: 16,
            page_policy: PagePolicy::Timeout,
            page_timeout: 480,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DramStats {
    pub reads: u64,
    pub writes: u64,
    pub row_hits: u64,
    pub row_misses: u64,
    pub row_conflicts: u64,
    /// Total read latency (request to data) in cycles.
    pub total_latency: u64,
    pub bus_busy_cycles: u64,
    pub bytes: u64,
    pub write_drains: u64,
    /// Row hits served ahead of an older request to another row of the same
    /// bank (FR-FCFS reordering).
    #[serde(default)]
    pub reordered_hits: u64,
    /// Column commands delayed by a read/write turnaround (tWTR / tRTW).
    #[serde(default)]
    pub turnarounds: u64,
    /// Activates delayed by a refresh.
    #[serde(default)]
    pub refresh_delays: u64,
}

const NONE: Cycle = Cycle::MAX;
/// Row epochs remembered per bank (older ones can no longer be joined).
const MAX_EPOCHS: usize = 16;

/// One activation of a row in a bank.
#[derive(Clone, Copy, Debug)]
struct Epoch {
    row: u64,
    /// Arrival of the request that opened the row: requests that arrived
    /// earlier are older than it in FCFS order.
    opened_at: Cycle,
    /// Activate command.
    act: Cycle,
    /// Latest column command booked in the epoch.
    last_col: Cycle,
    /// Precharge command, once a younger epoch follows (`NONE` while this is
    /// the bank's newest epoch: the page policy then decides).
    close: Cycle,
    /// Latest precharge before the next refresh (`NONE` without refresh).
    limit: Cycle,
    /// Column accesses served in the epoch (FR-FCFS cap: once `frfcfs_cap`
    /// have been served, a request no longer overtakes an older one to
    /// another row).
    served: u32,
}

#[derive(Clone)]
struct Bank {
    epochs: VecDeque<Epoch>,
    /// Column command slots (`max(tCCD, burst)` each).
    cols: Calendar,
}

#[derive(Clone, Default)]
struct Channel {
    /// Activate times in increasing order (for tRRD / tFAW).
    acts: Vec<Cycle>,
    /// Read column commands booked, in increasing order.
    rd: Vec<Cycle>,
    /// Write column commands booked, by column: (column, end of data, latest
    /// end of data of this and every earlier-column write).
    wr: Vec<(Cycle, Cycle, Cycle)>,
    /// Longest write (column to end of data) booked, to forget old writes.
    wr_span: Cycle,
    /// Posted writes: address, size and arrival at the controller.
    write_q: Vec<(Addr, u32, Cycle)>,
}

/// Timing parameters as cycles.
#[derive(Clone, Copy)]
struct Timing {
    cas: Cycle,
    rcd: Cycle,
    rp: Cycle,
    ras: Cycle,
    rrd: Cycle,
    faw: Cycle,
    ccd: Cycle,
    wtr: Cycle,
    rtw: Cycle,
    refi: Cycle,
    rfc: Cycle,
    timeout: Cycle,
}

#[derive(Clone)]
pub struct Dram {
    pub cfg: DramConfig,
    tm: Timing,
    banks: Vec<Bank>,
    chans: Vec<Channel>,
    /// Data-bus occupancy per channel, in bytes per cycle.
    bus: Vec<Calendar>,
    /// No request arrives before this cycle (see `MemSystem::advance`).
    pub(crate) floor: Cycle,
    pub stats: DramStats,
}

#[inline]
fn mix(x: u64) -> u64 {
    let mut h = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 29)
}

impl Dram {
    pub fn new(cfg: DramConfig) -> Self {
        let ch = cfg.channels.max(1) as usize;
        let nb = cfg.banks.max(1) as usize * ch;
        let bw = cfg.bytes_per_cycle.max(1.0).round() as u32;
        let tm = Timing {
            cas: cfg.t_cas as Cycle,
            rcd: cfg.t_rcd as Cycle,
            rp: cfg.t_rp as Cycle,
            ras: cfg.t_ras as Cycle,
            rrd: cfg.t_rrd as Cycle,
            faw: cfg.t_faw as Cycle,
            ccd: cfg.t_ccd.max(1) as Cycle,
            wtr: cfg.t_wtr as Cycle,
            rtw: cfg.t_rtw as Cycle,
            // Refresh needs room for a row cycle between refreshes.
            refi: if cfg.t_refi as u64 > cfg.t_rfc as u64 + cfg.t_ras as u64 + cfg.t_rp as u64 + cfg.t_rcd as u64 {
                cfg.t_refi as Cycle
            } else {
                0
            },
            rfc: cfg.t_rfc as Cycle,
            timeout: cfg.page_timeout as Cycle,
        };
        Dram {
            tm,
            banks: (0..nb).map(|_| Bank { epochs: VecDeque::new(), cols: Calendar::new(1) }).collect(),
            chans: (0..ch).map(|_| Channel::default()).collect(),
            bus: (0..ch).map(|_| Calendar::new(bw)).collect(),
            floor: 0,
            stats: DramStats::default(),
            cfg,
        }
    }

    /// Decode an address into (channel, global bank index, row).
    #[inline]
    pub(crate) fn map(&self, addr: Addr) -> (usize, usize, u64) {
        let il = self.cfg.interleave_bytes.max(64) as u64;
        let channels = self.cfg.channels.max(1) as u64;
        let banks = self.cfg.banks.max(1) as u64;
        let chunk = addr / il;
        let local = chunk / channels;
        let chunks_per_row = (self.cfg.row_bytes as u64 / il).max(1);
        // Row-sized groups of a channel; consecutive groups rotate through
        // the banks.
        let row_group = local / chunks_per_row;
        let row = row_group / banks;
        let (ch, bank) = match self.cfg.mapping {
            DramMapping::Linear => (chunk % channels, row_group % banks),
            // Offset by a hash of the row: two streams a fixed distance apart
            // do not persistently share a bank (digit-XOR folding cancels for
            // some distances, a multiplicative hash does not).
            DramMapping::BankHash => (chunk % channels, row_group.wrapping_add(mix(row)) % banks),
            // The channel offset depends on every bit above the column
            // within a channel row, so it is constant over a row group
            // (sequential data still interleaves perfectly) and both maps
            // stay bijective.
            DramMapping::Wide => (
                (chunk % channels + mix(row_group ^ 0x632B_E59B_D9B4_E019) % channels) % channels,
                row_group.wrapping_add(mix(row)) % banks,
            ),
        };
        (ch as usize, (ch * banks + bank) as usize, row)
    }

    // ------------------------------------------------------------ refresh

    #[inline]
    fn refresh_phase(&self, ch: usize) -> Cycle {
        ch as Cycle * self.tm.refi / self.chans.len() as Cycle
    }

    /// Latest precharge of a row activated at `act`: all banks are
    /// precharged before the next refresh of the channel.
    #[inline]
    fn refresh_limit(&self, ch: usize, act: Cycle) -> Cycle {
        let refi = self.tm.refi;
        if refi == 0 {
            return NONE;
        }
        let ph = self.refresh_phase(ch);
        let k = if act < ph + refi { 1 } else { (act - ph) / refi + 1 };
        (ph + k * refi).saturating_sub(self.tm.rp)
    }

    /// Earliest activate >= `a` outside a refresh that leaves the row its
    /// tRAS and the precharge before the next refresh.
    #[inline]
    fn refresh_ok(&self, ch: usize, mut a: Cycle) -> Cycle {
        let refi = self.tm.refi;
        if refi == 0 {
            return a;
        }
        let ph = self.refresh_phase(ch);
        if a >= ph + refi {
            let r = ph + (a - ph) / refi * refi;
            if a < r + self.tm.rfc {
                a = r + self.tm.rfc;
            }
        }
        let next = self.refresh_limit(ch, a) + self.tm.rp;
        if a + self.tm.ras + self.tm.rp > next {
            a = next + self.tm.rfc;
        }
        a
    }

    // ------------------------------------------------------------ activates

    /// Earliest activate >= `t` on channel `ch` that keeps tRRD and tFAW
    /// against every activate booked around it (not only the latest ones:
    /// requests are not booked in time order) and avoids refreshes. Returns
    /// the cycle and whether a refresh delayed it.
    fn act_slot(&self, ch: usize, t: Cycle) -> (Cycle, bool) {
        let (rrd, faw) = (self.tm.rrd, self.tm.faw);
        let acts = &self.chans[ch].acts;
        let mut c = self.refresh_ok(ch, t);
        let mut refreshed = c != t;
        // Each step moves to the next cycle at which a constraint lets go;
        // the first valid cycle is one of them.
        for _ in 0..4096 {
            let lo = acts.partition_point(|&a| a + faw <= c);
            let hi = lo + acts[lo..].partition_point(|&a| a < c + faw);
            let near = &acts[lo..hi];
            if near.iter().all(|&a| a.abs_diff(c) >= rrd) && faw_ok(near, c, faw) {
                let r = self.refresh_ok(ch, c);
                if r == c {
                    return (c, refreshed);
                }
                refreshed = true;
                c = r;
                continue;
            }
            c = near.iter().flat_map(|&a| [a + rrd, a + faw]).filter(|&x| x > c).min().unwrap_or(c + 1);
        }
        let end = acts.last().map_or(c, |&a| a.max(c) + rrd.max(faw));
        (self.refresh_ok(ch, end), refreshed)
    }

    fn book_act(&mut self, ch: usize, a: Cycle) {
        let acts = &mut self.chans[ch].acts;
        let i = acts.partition_point(|&x| x <= a);
        acts.insert(i, a);
    }

    // ------------------------------------------------------------ columns

    /// When the newest epoch `e` of a bank closes under the page policy (or
    /// for a refresh).
    #[inline]
    fn policy_close(&self, e: &Epoch, col_len: Cycle) -> Cycle {
        let c = match self.cfg.page_policy {
            PagePolicy::Open => NONE,
            PagePolicy::Closed => (e.last_col + col_len).max(e.act + self.tm.ras),
            PagePolicy::Timeout => (e.last_col + col_len + self.tm.timeout).max(e.act + self.tm.ras),
        };
        c.min(e.limit)
    }

    /// Earliest free column slot of bank `b` at or after `from`, after the
    /// read/write turnaround of channel `ch`. Returns the slot and whether a
    /// turnaround delayed it.
    fn col_slot(&self, ch: usize, b: usize, from: Cycle, write: bool, len: Cycle, xfer: Cycle) -> (Cycle, bool) {
        let s = &self.chans[ch];
        let (rtw, wtr) = (self.tm.rtw, self.tm.wtr);
        let mut c = from;
        let mut turned = false;
        for _ in 0..64 {
            c = self.banks[b].cols.first_span(c, len as u32);
            // Every booked column has been issued: a write needs tRTW after
            // each earlier read, and each later read needs tWTR after its
            // data; a read likewise against the booked writes.
            let t = if write {
                // Skip to the first gap between booked reads that fits.
                let span = self.tm.cas + xfer + wtr;
                let mut t = c;
                let mut i = s.rd.partition_point(|&r| r + rtw <= t);
                while let Some(&r) = s.rd.get(i) {
                    if r >= t + span {
                        break;
                    }
                    t = t.max(r + rtw);
                    i += 1;
                }
                t
            } else {
                // The writes with a column before c + tRTW: the latest end of
                // their data, plus tWTR, unless that is already past.
                let j = s.wr.partition_point(|&(w, _, _)| w < c + rtw);
                match j.checked_sub(1).map(|i| s.wr[i].2 + wtr) {
                    Some(t) if t > c => t,
                    _ => c,
                }
            };
            if t == c {
                break;
            }
            turned = true;
            c = t;
        }
        (c, turned)
    }

    /// Book one column access arriving at the controller at `t`; returns
    /// the column command cycle and the cycle its data has crossed the bus.
    fn column(&mut self, addr: Addr, bytes: u32, write: bool, t: Cycle) -> (Cycle, Cycle) {
        let (ch, b, row) = self.map(addr);
        let tm = self.tm;
        let xfer = (bytes as f64 / self.cfg.bytes_per_cycle.max(0.01)).ceil() as Cycle;
        let len = tm.ccd.max(xfer).max(1);
        let floor = self.floor;
        // A write drained into idle time that began in the past still
        // issues no earlier than the floor (nothing is booked below it).
        let t = t.max(floor);
        self.banks[b].cols.set_floor(floor);
        self.bus[ch].set_floor(floor);
        // Forget what no request can observe any more.
        {
            let s = &mut self.chans[ch];
            let cut = floor.saturating_sub(tm.faw);
            if s.acts.first().is_some_and(|&a| a < cut) {
                let k = s.acts.partition_point(|&a| a < cut);
                s.acts.drain(..k);
            }
            if s.rd.first().is_some_and(|&r| r + tm.rtw <= floor) {
                let k = s.rd.partition_point(|&r| r + tm.rtw <= floor);
                s.rd.drain(..k);
            }
            let span = s.wr_span + tm.wtr;
            // (The running maxima of the remaining writes may include the
            // forgotten ones; those ended before any request to come.)
            if s.wr.first().is_some_and(|&(w, _, _)| w + span <= floor) {
                let k = s.wr.partition_point(|&(w, _, _)| w + span <= floor);
                s.wr.drain(..k);
            }
            let ep = &mut self.banks[b].epochs;
            while ep.len() > 1 && ep[0].close <= floor {
                ep.pop_front();
            }
        }
        let c = match self.join(ch, b, row, write, t, len, xfer) {
            Some(c) => c,
            None => self.open_row(ch, b, row, write, t, len, xfer),
        };
        let done = self.bus[ch].reserve_amount(c + tm.cas, bytes.max(1));
        let s = &mut self.chans[ch];
        if write {
            let i = s.wr.partition_point(|&(w, _, _)| w <= c);
            let before = if i > 0 { s.wr[i - 1].2 } else { 0 };
            s.wr.insert(i, (c, done, before.max(done)));
            for x in s.wr[i + 1..].iter_mut() {
                if x.2 >= done {
                    break;
                }
                x.2 = done;
            }
            s.wr_span = s.wr_span.max(done - c);
        } else {
            let i = s.rd.partition_point(|&r| r <= c);
            s.rd.insert(i, c);
        }
        self.stats.bus_busy_cycles += xfer;
        self.stats.bytes += bytes as u64;
        (c, done)
    }

    /// Serve the access in an epoch of its row that is still open (or
    /// booked to open) when it arrives. Returns the column cycle.
    #[allow(clippy::too_many_arguments)]
    fn join(&mut self, ch: usize, b: usize, row: u64, write: bool, t: Cycle, len: Cycle, xfer: Cycle) -> Option<Cycle> {
        let n = self.banks[b].epochs.len();
        let fcfs = self.cfg.scheduler == DramScheduler::Fcfs;
        let cap = self.cfg.frfcfs_cap;
        for k in 0..n {
            let e = self.banks[b].epochs[k];
            if e.row != row {
                continue;
            }
            let newest = k + 1 == n;
            let close = if newest { self.policy_close(&e, len) } else { e.close };
            if t >= close {
                continue;
            }
            // Overtaking a request to another row that arrived first?
            let reorder = !newest && t >= self.banks[b].epochs[k + 1].opened_at;
            if reorder && (fcfs || (cap > 0 && e.served >= cap)) {
                continue;
            }
            let (c, turned) = self.col_slot(ch, b, t.max(e.act + self.tm.rcd), write, len, xfer);
            let end = c + len;
            if end > e.limit {
                continue;
            }
            let ep = &mut self.banks[b].epochs;
            if !newest && end > e.close {
                // The row stays open longer: the younger epochs move later.
                let d = end - e.close;
                ep[k].close += d;
                for y in ep.range_mut(k + 1..) {
                    y.act += d;
                    y.last_col += d;
                    if y.close != NONE {
                        y.close += d;
                    }
                }
            }
            let e = &mut ep[k];
            e.last_col = e.last_col.max(c);
            e.served += 1;
            if reorder {
                self.stats.reordered_hits += 1;
            }
            self.banks[b].cols.reserve_span(c, len as u32);
            self.stats.row_hits += 1;
            self.stats.turnarounds += turned as u64;
            return Some(c);
        }
        None
    }

    /// Open `row` in a new epoch after the bank's newest one. Returns the
    /// column cycle.
    #[allow(clippy::too_many_arguments)]
    fn open_row(&mut self, ch: usize, b: usize, row: u64, write: bool, t: Cycle, len: Cycle, xfer: Cycle) -> Cycle {
        let tm = self.tm;
        let last = self.banks[b].epochs.back().copied();
        let (mut ready, conflict) = match last {
            None => (t, false),
            Some(l) => {
                let pc = self.policy_close(&l, len);
                let close;
                let r = if t >= pc {
                    // Already precharged by the page policy or a refresh.
                    close = pc;
                    (t.max(pc + tm.rp), false)
                } else {
                    close = t.max(l.act + tm.ras).max(l.last_col + len);
                    (close + tm.rp, true)
                };
                self.banks[b].epochs.back_mut().unwrap().close = close;
                r
            }
        };
        let mut refreshed = false;
        let (act, c, turned) = loop {
            let (act, r) = self.act_slot(ch, ready);
            refreshed |= r;
            let (c, turned) = self.col_slot(ch, b, act + tm.rcd, write, len, xfer);
            let limit = self.refresh_limit(ch, act);
            if c + len <= limit {
                break (act, c, turned);
            }
            // The column would run into the next refresh.
            ready = limit + tm.rp + tm.rfc;
            refreshed = true;
        };
        self.book_act(ch, act);
        let limit = self.refresh_limit(ch, act);
        let bank = &mut self.banks[b];
        bank.epochs.push_back(Epoch { row, opened_at: t, act, last_col: c, close: NONE, limit, served: 1 });
        if bank.epochs.len() > MAX_EPOCHS {
            bank.epochs.pop_front();
        }
        bank.cols.reserve_span(c, len as u32);
        if conflict {
            self.stats.row_conflicts += 1;
        } else {
            self.stats.row_misses += 1;
        }
        self.stats.turnarounds += turned as u64;
        self.stats.refresh_delays += refreshed as u64;
        c
    }

    /// Read `bytes` at `addr` requested at `now`; returns completion cycle.
    pub fn access(&mut self, addr: Addr, bytes: u32, write: bool, now: Cycle) -> Cycle {
        if write {
            self.write(addr, bytes, now);
            return now + self.cfg.overhead as u64;
        }
        let half = self.cfg.overhead as u64 / 2;
        let ch = self.map(addr).0;
        if !self.chans[ch].write_q.is_empty() && self.reads_done(ch, now + half) {
            self.write_mode(ch, now + half);
        }
        let done = self.column(addr, bytes, false, now + half).1 + half;
        self.stats.reads += 1;
        self.stats.total_latency += done - now;
        done
    }

    /// Post a write. Writes wait in a per-channel write queue and are served
    /// in *write mode*, as in Ramulator's controller: the controller enters
    /// it when no read waits or when the queue reaches the high watermark
    /// (`write_queue`), and leaves it once reads wait and fewer writes than
    /// the low watermark (half of it) remain. The writes of one episode are
    /// issued row-sorted, so FR-FCFS serves them as row hits where it can,
    /// and reads after the episode pay the write-to-read turnaround.
    pub fn write(&mut self, addr: Addr, bytes: u32, now: Cycle) {
        self.stats.writes += 1;
        let ch = self.map(addr).0;
        let at = now + self.cfg.overhead as u64 / 2;
        self.chans[ch].write_q.push((addr, bytes, at));
        if self.reads_done(ch, at) || self.chans[ch].write_q.len() >= self.cfg.write_queue.max(1) as usize {
            self.write_mode(ch, at);
        }
    }

    /// No read of channel `ch` waits at `at`: every booked read column is
    /// earlier (the read queue is empty).
    #[inline]
    fn reads_done(&self, ch: usize, at: Cycle) -> bool {
        self.chans[ch].rd.last().is_none_or(|&r| r < at)
    }

    /// A write-mode episode on channel `ch`, decided at `at`: the oldest
    /// writes down to the low watermark and, when no read was pending since
    /// the latest read column (the read queue was empty), the writes that
    /// fit the idle time (at least one) without closing a row.
    fn write_mode(&mut self, ch: usize, at: Cycle) {
        let q_len = self.chans[ch].write_q.len();
        if q_len == 0 {
            return;
        }
        let idle = self.reads_done(ch, at);
        let start = match self.chans[ch].rd.last() {
            _ if !idle => at,
            Some(&r) => r + 1,
            None => self.floor,
        };
        let xfer = (64.0 / self.cfg.bytes_per_cycle.max(0.01)).ceil() as Cycle;
        let len = self.tm.ccd.max(xfer).max(1);
        // Down to the low watermark, oldest first.
        let lo = (self.cfg.write_queue.max(1) / 2) as usize;
        let force = (q_len + 1).saturating_sub(lo).min(q_len);
        if force > 0 {
            self.stats.write_drains += 1;
        }
        let mut batch: Vec<(Addr, u32, Cycle)> = self.chans[ch].write_q.drain(..force).collect();
        if idle {
            // Idle time: the writes it holds, among those that do not close a
            // row (a row hit, or a bank already precharged); the others wait
            // for a drain, where they are batched by row.
            let mut extra = (((at - start) / len) as usize + 1).saturating_sub(force);
            let mut k = 0;
            while extra > 0 && k < self.chans[ch].write_q.len() {
                let (a, _, t) = self.chans[ch].write_q[k];
                if self.no_conflict(a, t.max(start), len) {
                    batch.push(self.chans[ch].write_q.remove(k));
                    extra -= 1;
                } else {
                    k += 1;
                }
            }
        }
        // Row-hit friendly order: grouped by bank and row.
        batch.sort_by_key(|&(a, _, _)| {
            let (_, b, r) = self.map(a);
            (b, r)
        });
        for (a, bytes, t) in batch {
            self.column(a, bytes, true, t.max(start));
        }
    }

    /// An access to `a` at `t` would find its row open or its bank precharged.
    fn no_conflict(&self, a: Addr, t: Cycle, len: Cycle) -> bool {
        let (_, b, row) = self.map(a);
        self.banks[b].epochs.back().is_none_or(|l| l.row == row || t >= self.policy_close(l, len))
    }

    /// Forget all bookings (after functional warm-up) but keep the open rows.
    pub fn reset_timing(&mut self) {
        let bw = self.cfg.bytes_per_cycle.max(1.0).round() as u32;
        let banks = self.cfg.banks.max(1) as usize;
        for i in 0..self.banks.len() {
            let row = self.banks[i].epochs.back().map(|e| e.row);
            let limit = self.refresh_limit(i / banks, 0);
            let bank = &mut self.banks[i];
            bank.epochs.clear();
            bank.cols = Calendar::new(1);
            if let Some(row) = row {
                bank.epochs.push_back(Epoch { row, opened_at: 0, act: 0, last_col: 0, close: NONE, limit, served: 0 });
            }
        }
        for c in self.chans.iter_mut() {
            c.acts.clear();
            c.rd.clear();
            c.wr.clear();
            c.wr_span = 0;
            // Posted writes stay queued, but their arrival times belong to
            // the old timeline (a warm-up clock runs far ahead).
            for w in c.write_q.iter_mut() {
                w.2 = 0;
            }
        }
        for c in self.bus.iter_mut() {
            *c = Calendar::new(bw);
        }
        self.floor = 0;
    }
}

/// No window of `faw` cycles holds more than four activates once `c` is
/// added to `near` (the sorted activates within `faw` of `c`).
#[inline]
fn faw_ok(near: &[Cycle], c: Cycle, faw: Cycle) -> bool {
    if near.len() < 4 {
        return true;
    }
    let p = near.partition_point(|&a| a <= c);
    // Windows of five consecutive activates (c included) that contain c.
    let at = |i: usize| {
        if i < p {
            near[i]
        } else if i == p {
            c
        } else {
            near[i - 1]
        }
    };
    let m = near.len() + 1;
    (p.saturating_sub(4)..=p).filter(|&i| i + 4 < m).all(|i| at(i + 4) - at(i) >= faw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_timing_forgets_when_queued_writes_arrived() {
        // A write posted late in a functional warm-up (its clock runs far
        // ahead) and still queued when the timing is reset used to keep its
        // arrival time: the first read afterwards drained it there and
        // queued behind it, millions of cycles later (SMARTS sampling
        // reported a deadlock).
        let cfg = DramConfig::default();
        let mut d = Dram::new(cfg.clone());
        let w = 0;
        let mut rows = (1..).map(|k: u64| k * cfg.row_bytes as u64).filter(|&a| d.map(a).1 == d.map(w).1);
        let (r, r2) = (rows.next().unwrap(), rows.next().unwrap());
        d.access(r, 64, false, 2_000_000);
        d.write(w, 64, 1_000_000);
        assert_eq!(d.chans[0].write_q.len(), 1, "the write waits behind the later read");
        d.reset_timing();
        // A third row of the same bank: no row hit on what stayed open.
        let t = d.access(r2, 64, false, 100);
        assert!(t < 2_000, "read after the reset done at {t}");
        assert_eq!(d.stats.writes, 1);
    }

    #[test]
    fn idle_write_drains_never_book_below_the_floor() {
        // A write queued behind a read is drained in the idle time after
        // that read, which may already be in the past (below the floor the
        // memory system advanced to): its column must still be booked at or
        // after the floor (calendars are never queried below it; a debug
        // build asserted).
        let cfg = DramConfig::default();
        let mut d = Dram::new(cfg.clone());
        d.access(0, 64, false, 0);
        let r = *d.chans[0].rd.last().unwrap();
        // A row hit on the open row of the read.
        let other = (1..).map(|k: u64| k * 64).find(|&a| d.map(a) == d.map(0)).unwrap();
        d.write(other, 64, 0);
        assert_eq!(d.chans[0].write_q.len(), 1, "the write waits behind the read");
        let floor = r + d.tm.rtw - 1;
        d.floor = floor;
        let row2 = (1..).map(|k: u64| k * cfg.row_bytes as u64).find(|&a| d.map(a).0 == 0).unwrap();
        d.access(row2, 64, false, floor);
        assert!(d.chans[0].write_q.is_empty(), "the write was drained");
        assert!(d.chans[0].wr.iter().all(|&(w, _, _)| w >= floor), "{:?} below {floor}", d.chans[0].wr);
    }

    #[test]
    fn dram_row_hits_have_higher_bandwidth_than_conflicts() {
        let cfg = DramConfig::default();
        let row = cfg.row_bytes as u64;
        // Same row: sequential lines.
        let mut d = Dram::new(cfg.clone());
        let mut last = 0;
        for i in 0..100u64 {
            last = last.max(d.access(i * 64 % row, 64, false, i));
        }
        let seq_bw = 100.0 * 64.0 / last as f64;
        // Same bank, different rows every access.
        let mut d = Dram::new(cfg.clone());
        let target = d.map(0).1;
        let conflicting: Vec<u64> = (0..).map(|k: u64| k * row).filter(|&a| d.map(a).1 == target).take(100).collect();
        let mut last2 = 0;
        for (i, &a) in conflicting.iter().enumerate() {
            last2 = last2.max(d.access(a, 64, false, i as u64));
        }
        let conf_bw = 100.0 * 64.0 / last2 as f64;
        assert!(seq_bw > 4.0 * conf_bw, "row hits {seq_bw:.2} B/cyc vs conflicts {conf_bw:.2} B/cyc");
        assert!(seq_bw <= cfg.bytes_per_cycle + 1e-9);
    }

    #[test]
    fn dram_activate_limits_follow_time_not_booking_order() {
        // A request booked first but far in the future must not delay an
        // earlier request to another bank through tRRD / tFAW.
        let cfg = DramConfig::default();
        let mut d = Dram::new(cfg.clone());
        let far = d.access(0, 64, false, 100_000);
        assert!(far > 100_000);
        let other = (1..).map(|k: u64| k * cfg.row_bytes as u64).find(|&a| d.map(a).1 != d.map(0).1).unwrap();
        let t = d.access(other, 64, false, 0);
        // overhead + tRCD + tCAS + burst on a closed bank.
        let burst = (64.0 / cfg.bytes_per_cycle).ceil() as u64;
        let expect = cfg.overhead as u64 + cfg.t_rcd as u64 + cfg.t_cas as u64 + burst;
        assert_eq!(t, expect, "an idle bank must not wait for a later booking");
    }

    #[test]
    fn dram_tfaw_limits_activates_per_window() {
        let cfg = DramConfig { t_rrd: 1, t_faw: 100, ..DramConfig::default() };
        let mut d = Dram::new(cfg.clone());
        // Five row misses to five different banks at the same time: the
        // fifth activate waits for the tFAW window.
        let mut banks = std::collections::BTreeSet::new();
        let addrs: Vec<u64> =
            (0..).map(|k: u64| k * cfg.row_bytes as u64).filter(|&a| banks.insert(d.map(a).1)).take(5).collect();
        let t: Vec<u64> = addrs.iter().map(|&a| d.access(a, 64, false, 0)).collect();
        assert!(t[..4].iter().all(|&x| x < t[0] + 4 * 8 + 4), "first four overlap: {t:?}");
        assert!(t[4] >= t[0] + 100, "fifth activate must respect tFAW: {t:?}");
    }

    #[test]
    fn dram_reads_keep_pace_with_an_aliased_write_stream() {
        // Reads and writes to rows that share banks (buffers 4 GiB apart), at a
        // third of the peak bandwidth: the stream must keep up. Before the
        // fix, booking-order activates and bank spans reserved across tFAW
        // waits made it take twice the arrival time and grow without bound.
        let cfg = DramConfig {
            t_cas: 40,
            t_rcd: 40,
            t_rp: 40,
            t_ras: 60,
            t_rrd: 8,
            t_faw: 40,
            t_ccd: 4,
            banks: 16,
            row_bytes: 2048,
            bytes_per_cycle: 16.0,
            channels: 4,
            interleave_bytes: 256,
            overhead: 80,
            write_queue: 64,
            ..DramConfig::default()
        };
        let mut d = Dram::new(cfg);
        let n = 4000u64;
        let mut last = 0;
        for i in 0..n {
            last = last.max(d.access(i * 32, 32, false, 3 * i));
            d.access((1 << 32) + i * 32, 32, true, 3 * i);
        }
        assert!(last < 3 * n + 1500, "stream finished at {last}, arrivals end at {}", 3 * n);
    }

    fn burst(cfg: &DramConfig) -> u64 {
        (64.0 / cfg.bytes_per_cycle).ceil() as u64
    }

    /// Addresses of `n` different rows in the bank of address 0.
    fn same_bank(d: &Dram, n: usize) -> Vec<u64> {
        let (row, b0) = (d.cfg.row_bytes as u64, d.map(0).1);
        (0..).map(|k: u64| k * row).filter(|&a| d.map(a).1 == b0).take(n).collect()
    }

    #[test]
    fn idle_latencies_follow_the_page_policy() {
        let quiet = DramConfig { t_refi: 0, ..DramConfig::default() };
        let (o, rcd, rp, cas) = (quiet.overhead as u64, quiet.t_rcd as u64, quiet.t_rp as u64, quiet.t_cas as u64);
        let b = burst(&quiet);
        let (miss, hit, conflict) = (o + rcd + cas + b, o + cas + b, o + rp + rcd + cas + b);
        for (policy, same_row, other_row) in
            [(PagePolicy::Open, hit, conflict), (PagePolicy::Closed, miss, miss), (PagePolicy::Timeout, miss, miss)]
        {
            let mut d = Dram::new(DramConfig { page_policy: policy, ..quiet.clone() });
            let a = same_bank(&d, 2);
            assert_eq!(d.access(a[0], 64, false, 0), miss, "{policy:?}: cold");
            // Long after: the row was closed unless the policy is open.
            assert_eq!(d.access(a[0] + 64, 64, false, 10_000) - 10_000, same_row, "{policy:?}: same row");
            assert_eq!(d.access(a[1], 64, false, 20_000) - 20_000, other_row, "{policy:?}: other row");
        }
        // Within the timeout the row is still open.
        let mut d = Dram::new(quiet.clone());
        let a = same_bank(&d, 1)[0];
        let t0 = d.access(a, 64, false, 0);
        assert_eq!(d.access(a + 64, 64, false, t0) - t0, hit);
    }

    #[test]
    fn refresh_blocks_the_channel_for_trfc() {
        let cfg = DramConfig::default();
        let (half, refi, rfc) = (cfg.overhead as u64 / 2, cfg.t_refi as u64, cfg.t_rfc as u64);
        let miss = (cfg.t_rcd + cfg.t_cas) as u64 + burst(&cfg);
        let mut d = Dram::new(cfg.clone());
        // Arriving at the controller as the first refresh starts: the
        // activate waits for its end.
        let t = refi - half;
        assert_eq!(d.access(0, 64, false, t), refi + rfc + miss + half);
        assert_eq!(d.stats.refresh_delays, 1);
        // A row opened just before a refresh is closed by it: the next
        // access to it is a miss, not a hit.
        let mut d = Dram::new(cfg.clone());
        d.access(0, 64, false, 2 * refi - 400);
        let after = 2 * refi + rfc + 10;
        assert_eq!(d.access(64, 64, false, after) - after, cfg.overhead as u64 + miss);
        assert_eq!((d.stats.row_hits, d.stats.row_misses), (0, 2));
    }

    #[test]
    fn reads_wait_twtr_after_write_data() {
        let base = DramConfig { t_refi: 0, ..DramConfig::default() };
        let run = |cfg: DramConfig| {
            let mut d = Dram::new(cfg);
            // A write on an idle channel is issued at once; a read to another
            // bank right after it waits for the write's data plus tWTR.
            let other = (1..).map(|k: u64| k * 8192).find(|&a| d.map(a).1 != d.map(0).1).unwrap();
            d.access(0, 64, true, 0);
            (d.access(other, 64, false, 1), d.stats.turnarounds)
        };
        let (with, turns) = run(base.clone());
        let (without, _) = run(DramConfig { t_wtr: 0, t_rtw: 0, ..base.clone() });
        let half = base.overhead as u64 / 2;
        let write_end = half + (base.t_rcd + base.t_cas) as u64 + burst(&base);
        let expect = write_end + base.t_wtr as u64 + base.t_cas as u64 + burst(&base) + half;
        assert_eq!(with, expect.max(without));
        assert!(with > without && turns == 1, "{with} vs {without}");
    }

    #[test]
    fn frfcfs_serves_row_hits_ahead_of_an_older_conflict() {
        // Two streams interleaved request by request in one bank.
        let cfg = DramConfig { t_refi: 0, ..DramConfig::default() };
        let run = |scheduler, cap| {
            let mut d = Dram::new(DramConfig { scheduler, frfcfs_cap: cap, ..cfg.clone() });
            let rows = same_bank(&d, 2);
            let mut last = 0;
            for i in 0..256u64 {
                let a = rows[(i % 2) as usize] + (i / 2) * 64 % cfg.row_bytes as u64;
                last = last.max(d.access(a, 64, false, i * 4));
            }
            (d.stats.row_hits, d.stats.reordered_hits, last)
        };
        let (fcfs_hits, fcfs_reordered, fcfs_end) = run(DramScheduler::Fcfs, 16);
        let (fr_hits, fr_reordered, fr_end) = run(DramScheduler::FrFcfs, 16);
        let (cap4_hits, _, _) = run(DramScheduler::FrFcfs, 4);
        assert_eq!(fcfs_reordered, 0);
        assert!(fcfs_hits < 32, "FCFS alternates rows: {fcfs_hits} hits");
        assert!(fr_hits > 200 && fr_reordered > 0, "FR-FCFS hits {fr_hits}");
        assert!(cap4_hits < fr_hits && cap4_hits > fcfs_hits, "cap 4: {cap4_hits} hits");
        assert!(fr_end * 3 < fcfs_end, "FR-FCFS {fr_end} vs FCFS {fcfs_end} cycles");
    }

    #[test]
    fn activates_respect_trrd_and_tfaw_whatever_the_booking_order() {
        let cfg = DramConfig { t_refi: 0, ..DramConfig::default() };
        let mut d = Dram::new(cfg.clone());
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..3000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Random rows, booked in random time order over 20k cycles.
            d.access((x >> 20) & !63, 64, false, x % 20_000);
        }
        let acts = &d.chans[0].acts;
        assert!(acts.len() > 500);
        assert!(acts.windows(2).all(|w| w[1] - w[0] >= cfg.t_rrd as u64), "tRRD violated");
        assert!(acts.windows(5).all(|w| w[4] - w[0] >= cfg.t_faw as u64), "tFAW violated");
    }

    #[test]
    fn wide_mapping_spreads_power_of_two_strides_over_channels() {
        let base = crate::gpu::preset("edu-small").unwrap().dram;
        let stride = (base.channels * base.interleave_bytes) as u64;
        for (mapping, min_channels) in [(DramMapping::Linear, 1), (DramMapping::BankHash, 1), (DramMapping::Wide, 4)] {
            let d = Dram::new(DramConfig { mapping, ..base.clone() });
            let used: std::collections::BTreeSet<usize> = (0..256).map(|k| d.map(k * stride).0).collect();
            assert!(used.len() >= min_channels && (min_channels > 1 || used.len() == 1), "{mapping:?}: {used:?}");
            // Every mapping is a bijection: distinct lines, distinct locations.
            let mut seen = std::collections::HashSet::new();
            for line in 0..1u64 << 16 {
                let a = line * 64;
                let (ch, b, row) = d.map(a);
                let col = (a / base.interleave_bytes as u64 / base.channels as u64)
                    % (base.row_bytes / base.interleave_bytes) as u64;
                assert!(seen.insert((ch, b, row, col, a % base.interleave_bytes as u64)), "{mapping:?} aliases {a:#x}");
            }
        }
    }

    /// Four strided streams 256 KiB apart (the GPU `stream_read` pattern)
    /// offered faster than the bus: the bandwidth reached no longer depends
    /// on the footprint. Rows used to stay open in arrival order, so the
    /// streams that shared a bank thrashed it and the bandwidth at 2 MiB was
    /// half of that at 512 KiB.
    #[test]
    fn streaming_bandwidth_does_not_depend_on_the_footprint() {
        let cfg = crate::gpu::preset("edu-small").unwrap().dram;
        let peak = cfg.bytes_per_cycle * cfg.channels as f64;
        let mut bws = Vec::new();
        for shift in 14..=19 {
            let n = 1u64 << shift;
            let mut d = Dram::new(cfg.clone());
            let mut last = 0;
            // The streams advance together, two sectors per cycle in all
            // (the bus peak), wrapping around their footprint.
            for i in 0..n {
                let (s, k) = (i % 4, i / 4);
                let a = s * (256 << 10) + (k * 32) % (n * 8);
                last = last.max(d.access(a, 32, false, i / 2));
            }
            bws.push(n as f64 * 32.0 / last as f64);
        }
        let max = bws.iter().cloned().fold(0.0, f64::max);
        assert!(bws.iter().all(|&b| b > 0.9 * max), "bandwidth vs footprint: {bws:?}");
        assert!(max > 0.75 * peak, "{bws:?} of {peak} B/cycle");
    }
}
