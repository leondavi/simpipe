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
//!   row-hit-first scheduler serves queued hits before the conflict, as long
//!   as it fits before that epoch's booked precharge (the younger epochs have
//!   already answered their requests). At most `frfcfs_cap` requests may
//!   overtake a waiting conflict this way (FR-FCFS-Cap), so a stream cannot
//!   starve another row.
//! * A request to another row opens a new epoch after the bank's newest one:
//!   precharge once tRAS and the columns allow it (tRTP after a read
//!   column, tWR after the end of write data), then tRP, then an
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
//! * Write data follows its column command after the write latency (CWL),
//!   read data after tCAS.
//! * Read/write turnaround: a read column waits tWTR after the data of a
//!   write (or of a whole write-drain batch); a write column waits tRTW after
//!   a read column.
//! * Writes are posted into a per-channel write queue and drained in
//!   row-sorted batches between a high and a low watermark; a write to the
//!   open row of an idle bank is issued at once.
//!
//! * Bank groups (`bank_groups > 1`): column commands to the same bank group
//!   are spaced `t_ccd_l` (per-group reservation calendar), activates to the
//!   same group `t_rrd_l`, and a read waits `t_wtr_l` after write data of its
//!   own group; across groups the short values `t_ccd`, `t_rrd` and `t_wtr`
//!   apply. Consecutive `interleave_bytes` chunks of a channel rotate through
//!   the groups. With one group the model is the one without bank groups.
//!
//! The model runs on core cycles: [`Dram::new`] takes timings in core cycles.
//! A configuration counts its timings in cycles of `clock_ghz` (the DRAM
//! clock, or a reference clock); [`DramConfig::at_clock`] converts them to
//! the cycles of a given core clock.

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
    /// DRAM technology the device keys were last loaded from
    /// (`custom` = the keys as written). Setting this key loads the preset
    /// (see [`DramConfig::apply_preset`]); it is a label afterwards.
    pub preset: String,
    /// Clock, in GHz, whose cycles the timing keys (`t_*`, `overhead`,
    /// `page_timeout`) and `bytes_per_cycle` count. The model converts them
    /// to core cycles with the core clock, so a DRAM access keeps its time in
    /// nanoseconds when the core clock changes. A DRAM preset sets the
    /// device's command clock (the keys are then JEDEC nCK values); the
    /// defaults count cycles of a 3 GHz reference clock. 0 = the keys are
    /// core cycles and do not follow the core clock.
    pub clock_ghz: f64,
    /// Column access (row hit) latency (tCL / tCAS).
    pub t_cas: u32,
    /// Row activate to column command (tRCD).
    pub t_rcd: u32,
    /// Precharge latency (tRP).
    pub t_rp: u32,
    /// Minimum time a row stays open after activation (activate -> precharge).
    pub t_ras: u32,
    /// Minimum spacing of activates to different banks of a channel
    /// (tRRD_S: different bank groups, or every activate without groups).
    pub t_rrd: u32,
    /// Activate spacing within one bank group (tRRD_L; 0 = `t_rrd`).
    pub t_rrd_l: u32,
    /// Window in which at most four activates may be issued per channel.
    pub t_faw: u32,
    /// Minimum spacing of column commands to the same bank (tCCD_S). Column
    /// commands to different banks are spaced by their data bursts on the
    /// channel bus, which is the channel-wide tCCD_S of the JEDEC devices
    /// (one burst, BL/2 clocks, in DDR4, DDR5 and GDDR6); with bank groups,
    /// `t_ccd_l` spaces the columns of a group.
    pub t_ccd: u32,
    /// Column command spacing within one bank group (tCCD_L; 0 = `t_ccd`).
    pub t_ccd_l: u32,
    /// Write-to-read turnaround: a read column command waits this long after
    /// the end of write data on its channel (tWTR_S).
    pub t_wtr: u32,
    /// Write-to-read turnaround after write data of the same bank group
    /// (tWTR_L; 0 = `t_wtr`).
    pub t_wtr_l: u32,
    /// Read-to-write turnaround: a write column command waits this long after
    /// a read column command on its channel.
    pub t_rtw: u32,
    /// Write latency (CWL / WL): write data starts this long after its
    /// column command.
    pub t_cwl: u32,
    /// Write recovery (tWR): a row is precharged no earlier than this long
    /// after the end of the data of its last write.
    pub t_wr: u32,
    /// Read to precharge (tRTP): a row is precharged no earlier than this
    /// long after its last read column command.
    pub t_rtp: u32,
    /// Refresh interval (all-bank refresh per channel); 0 disables refresh.
    pub t_refi: u32,
    /// Refresh cycle time: the channel's banks are unavailable this long at
    /// every refresh.
    pub t_rfc: u32,
    pub banks: u32,
    /// Bank groups per channel (`banks` must be a multiple). 1 = no bank
    /// groups: the `_l` timings are not used.
    pub bank_groups: u32,
    pub row_bytes: u32,
    /// Data bandwidth of *each channel* in bytes per `clock_ghz` cycle.
    pub bytes_per_cycle: f64,
    pub channels: u32,
    /// Address interleaving granularity across channels (bytes).
    pub interleave_bytes: u32,
    /// Address to channel/bank/row mapping.
    pub mapping: DramMapping,
    /// Fixed controller + interconnect overhead (split request/response).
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
    /// Idle time after which a row is closed (`page_policy = "timeout"`).
    pub page_timeout: u32,
}

impl Default for DramConfig {
    fn default() -> Self {
        // DDR4-3200 (22-22-22, x8 8 Gb devices), one 64-bit channel, in
        // cycles of a 3 GHz reference clock (the clock of the CPU presets):
        // 1 tCK = 0.625 ns = 1.875 cycles. No bank groups, as in the model
        // of earlier versions; `preset = "ddr4-3200"` loads the JEDEC values
        // with four bank groups.
        DramConfig {
            preset: "custom".into(),
            clock_ghz: 3.0,
            t_cas: 42,
            t_rcd: 42,
            t_rp: 42,
            t_ras: 96,
            t_rrd: 15,
            t_rrd_l: 0,
            t_faw: 90,
            t_ccd: 8,
            t_ccd_l: 0,
            // tWTR_L = 7.5 ns; tRTW = CL - CWL + BL/2 + 2 = 12 tCK.
            t_wtr: 22,
            t_wtr_l: 0,
            t_rtw: 22,
            // CWL 16 tCK, tWR 15 ns, tRTP max(4 tCK, 7.5 ns).
            t_cwl: 30,
            t_wr: 45,
            t_rtp: 23,
            // tREFI = 7.8 us, tRFC = 350 ns (8 Gb).
            t_refi: 23_400,
            t_rfc: 1050,
            banks: 16,
            bank_groups: 1,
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

impl DramConfig {
    /// The configuration with every timing (`t_*`, `overhead`,
    /// `page_timeout`) and `bytes_per_cycle` in cycles of a `core_ghz`
    /// clock, as [`Dram::new`] expects them. A cycle count `n` of
    /// `clock_ghz` becomes `ceil(n * core_ghz / clock_ghz)` core cycles (a
    /// command cannot issue before its constraint has elapsed). The result
    /// has `clock_ghz = 0` (core cycles). Unchanged when `clock_ghz` is 0 or
    /// equals `core_ghz`.
    pub fn at_clock(&self, core_ghz: f64) -> DramConfig {
        let mut c = self.clone();
        c.clock_ghz = 0.0;
        if !(self.clock_ghz > 0.0 && core_ghz > 0.0 && core_ghz.is_finite()) {
            return c;
        }
        let r = core_ghz / self.clock_ghz;
        if r == 1.0 {
            return c;
        }
        let cyc = |n: u32| -> u32 { (n as f64 * r - 1e-9).ceil().clamp(0.0, u32::MAX as f64) as u32 };
        for (dst, src) in [
            (&mut c.t_cas, self.t_cas),
            (&mut c.t_rcd, self.t_rcd),
            (&mut c.t_rp, self.t_rp),
            (&mut c.t_ras, self.t_ras),
            (&mut c.t_rrd, self.t_rrd),
            (&mut c.t_rrd_l, self.t_rrd_l),
            (&mut c.t_faw, self.t_faw),
            (&mut c.t_ccd, self.t_ccd),
            (&mut c.t_ccd_l, self.t_ccd_l),
            (&mut c.t_wtr, self.t_wtr),
            (&mut c.t_wtr_l, self.t_wtr_l),
            (&mut c.t_rtw, self.t_rtw),
            (&mut c.t_cwl, self.t_cwl),
            (&mut c.t_wr, self.t_wr),
            (&mut c.t_rtp, self.t_rtp),
            (&mut c.t_refi, self.t_refi),
            (&mut c.t_rfc, self.t_rfc),
            (&mut c.overhead, self.overhead),
            (&mut c.page_timeout, self.page_timeout),
        ] {
            *dst = cyc(src);
        }
        c.bytes_per_cycle = self.bytes_per_cycle / r;
        c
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
    /// Data-bus busy cycles of each channel (summing to `bus_busy_cycles`):
    /// like it, booked when a transfer is scheduled, which can be ahead of
    /// the simulated time.
    #[serde(default)]
    pub channel_busy_cycles: Vec<u64>,
    /// Of `channel_busy_cycles`, the cycles booked at or after the cycle of
    /// the snapshot (filled by snapshots of a run in progress or ended; not
    /// a cumulative counter): the busy time that has elapsed is the
    /// difference.
    #[serde(default)]
    pub channel_busy_ahead: Vec<u64>,
    /// Reads and writes requested from each channel.
    #[serde(default)]
    pub channel_reads: Vec<u64>,
    #[serde(default)]
    pub channel_writes: Vec<u64>,
}

/// Add `n` to entry `i` of a per-channel counter of `len` channels.
#[inline]
fn bump_channel(v: &mut Vec<u64>, i: usize, len: usize, n: u64) {
    if v.len() < len {
        v.resize(len, 0);
    }
    v[i] += n;
}

const NONE: Cycle = Cycle::MAX;
/// Data-bus capacity units per byte: the bus calendar counts sixteenths of
/// a byte, so a fractional `bytes_per_cycle` (a DRAM clock that is not a
/// multiple of the core clock) keeps its bandwidth to 1/16 byte per cycle.
const BUS_SCALE: u32 = 16;
/// How far ahead of an access's arrival its bank may be booked (for
/// accesses that arrived after it) before the access is served in an idle
/// stretch between those bookings instead of after them. Requests are not
/// booked in time order; a bank booked this far ahead only comes from a
/// backlog far larger than any queue of the controller.
const GAP_WAIT: Cycle = 4096;
/// Row epochs remembered per bank (older ones can no longer be joined).
const MAX_EPOCHS: usize = 16;
/// Refresh intervals an activate may be pushed across before the
/// controller stops avoiding refreshes (only timings that no validated
/// configuration has get there).
const MAX_REFRESH_WINDOWS: u32 = 1024;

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
    /// Earliest precharge its columns allow (tRTP after each read column,
    /// tWR after the end of each write's data).
    pre_ok: Cycle,
    /// Column accesses served in the epoch (FR-FCFS cap: once `frfcfs_cap`
    /// have been served, a request no longer overtakes an older one to
    /// another row).
    served: u32,
}

#[derive(Clone)]
struct Bank {
    epochs: VecDeque<Epoch>,
    /// The bank is precharged (ready for an activate) from this cycle on
    /// before its oldest remembered epoch: the precharge of the epochs
    /// forgotten so far, plus tRP.
    free: Cycle,
    /// Column command slots (`max(tCCD, burst)` each).
    cols: Calendar,
}

impl Bank {
    /// Forget the oldest epoch (one with a younger one: its precharge is
    /// booked).
    #[inline]
    fn forget_oldest(&mut self, rp: Cycle) {
        if let Some(e) = self.epochs.pop_front() {
            self.free = self.free.max(e.close.saturating_add(rp));
        }
    }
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
    /// Per bank group (only with bank groups): its activates (tRRD_L), read
    /// columns and writes (tWTR_L), kept like `acts`, `rd` and `wr`.
    acts_g: Vec<Vec<Cycle>>,
    rd_g: Vec<Vec<Cycle>>,
    wr_g: Vec<Vec<(Cycle, Cycle, Cycle)>>,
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
    cwl: Cycle,
    wr: Cycle,
    rtp: Cycle,
    refi: Cycle,
    rfc: Cycle,
    timeout: Cycle,
    /// Bank groups per channel (1 = none).
    bg: usize,
    /// Same-group spacings (equal to the short ones without bank groups).
    ccd_l: Cycle,
    rrd_l: Cycle,
    wtr_l: Cycle,
}

impl Timing {
    /// Columns of a bank group are spaced by a per-group calendar.
    #[inline]
    fn group_ccd(&self) -> bool {
        self.ccd_l > self.ccd
    }
    #[inline]
    fn group_rrd(&self) -> bool {
        self.rrd_l > self.rrd
    }
    #[inline]
    fn group_wtr(&self) -> bool {
        self.wtr_l > self.wtr
    }
    /// Data latency of a column command.
    #[inline]
    fn data_lat(&self, write: bool) -> Cycle {
        if write {
            self.cwl
        } else {
            self.cas
        }
    }
}

/// The data of one column access: its column slot (`max(tCCD, burst)`),
/// its burst at the bus bandwidth, and its bus capacity units.
#[derive(Clone, Copy)]
struct Burst {
    len: Cycle,
    xfer: Cycle,
    units: u32,
}

#[derive(Clone)]
pub struct Dram {
    pub cfg: DramConfig,
    tm: Timing,
    banks: Vec<Bank>,
    chans: Vec<Channel>,
    /// Data-bus occupancy per channel, in `1 / BUS_SCALE` bytes per cycle.
    bus: Vec<Calendar>,
    /// Bus units (`1 / BUS_SCALE` bytes) of each channel's transfers not yet
    /// counted as a whole busy cycle (the busy counters are exact: a
    /// transfer shorter than a cycle counts its fraction).
    bus_rem: Vec<u64>,
    /// Column slots per bank group (`t_ccd_l` each), `channel * bg + group`;
    /// empty unless `t_ccd_l > t_ccd` with bank groups.
    groups: Vec<Calendar>,
    /// No request arrives before this cycle (see `MemSystem::advance`).
    pub(crate) floor: Cycle,
    pub stats: DramStats,
    /// Largest bookkeeping footprint seen (see [`Dram::storage`]), sampled
    /// every 64 column accesses.
    #[cfg(test)]
    pub(crate) peak_storage: usize,
    #[cfg(test)]
    columns: u64,
    /// Every command booked, for the timing checker (`None`: not kept).
    #[cfg(test)]
    pub(crate) log: Option<Vec<check::Cmd>>,
    /// Activate of the epoch the latest column was booked in (for `log`).
    #[cfg(test)]
    last_act: Cycle,
    /// Address of every posted write (`None`: not kept).
    #[cfg(test)]
    pub(crate) wlog: Option<Vec<Addr>>,
}

#[inline]
fn mix(x: u64) -> u64 {
    let mut h = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 29)
}

/// Bus calendar capacity for `bytes_per_cycle` (see [`BUS_SCALE`]),
/// rounded to the nearest unit. (Rounding down would keep the sustained
/// bandwidth at or below the configured one, at most 1/16 byte per cycle
/// lower instead of at most 1/32 higher, but then every burst that fits a
/// whole number of cycles exactly takes a cycle more: a 64-byte line of
/// `ddr4-3200` behind a 2 GHz core, 12.8 bytes per cycle, 6 cycles instead
/// of 5.)
#[inline]
fn bus_cap(bytes_per_cycle: f64) -> u32 {
    (bytes_per_cycle.max(1.0 / BUS_SCALE as f64) * BUS_SCALE as f64).round() as u32
}

/// Insert a write booked at column `c` with data ending at `done` into a
/// column-ordered write list with running maxima of the data ends.
fn insert_write(wr: &mut Vec<(Cycle, Cycle, Cycle)>, c: Cycle, done: Cycle) {
    let i = wr.partition_point(|&(w, _, _)| w <= c);
    let before = if i > 0 { wr[i - 1].2 } else { 0 };
    wr.insert(i, (c, done, before.max(done)));
    for x in wr[i + 1..].iter_mut() {
        if x.2 >= done {
            break;
        }
        x.2 = done;
    }
}

/// Drop the writes of `wr` whose data and turnaround `span` ended before
/// `floor`.
fn forget_writes(wr: &mut Vec<(Cycle, Cycle, Cycle)>, span: Cycle, floor: Cycle) {
    if wr.first().is_some_and(|&(w, _, _)| w + span <= floor) {
        let k = wr.partition_point(|&(w, _, _)| w + span <= floor);
        wr.drain(..k);
    }
}

/// Activates within `win` of `c` in the sorted list `acts`.
#[inline]
fn around(acts: &[Cycle], c: Cycle, win: Cycle) -> &[Cycle] {
    let lo = acts.partition_point(|&a| a + win <= c);
    let hi = lo + acts[lo..].partition_point(|&a| a < c + win);
    &acts[lo..hi]
}

impl Dram {
    /// A controller for `cfg`, whose timings are in core cycles (convert a
    /// configuration with [`DramConfig::at_clock`] first).
    pub fn new(cfg: DramConfig) -> Self {
        let ch = cfg.channels.max(1) as usize;
        let nb = cfg.banks.max(1) as usize * ch;
        let bw = bus_cap(cfg.bytes_per_cycle);
        let bg =
            if cfg.bank_groups > 1 && cfg.banks.is_multiple_of(cfg.bank_groups) { cfg.bank_groups as usize } else { 1 };
        let long = |l: u32, s: u32| (if bg > 1 && l > s { l } else { s }) as Cycle;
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
            cwl: cfg.t_cwl as Cycle,
            wr: cfg.t_wr as Cycle,
            rtp: cfg.t_rtp as Cycle,
            // Refresh needs room for a row cycle between refreshes.
            refi: if cfg.t_refi as u64 > cfg.t_rfc as u64 + cfg.t_ras as u64 + cfg.t_rp as u64 + cfg.t_rcd as u64 {
                cfg.t_refi as Cycle
            } else {
                0
            },
            rfc: cfg.t_rfc as Cycle,
            timeout: cfg.page_timeout as Cycle,
            bg,
            ccd_l: long(cfg.t_ccd_l, cfg.t_ccd.max(1)),
            rrd_l: long(cfg.t_rrd_l, cfg.t_rrd),
            wtr_l: long(cfg.t_wtr_l, cfg.t_wtr),
        };
        let per_group = if bg > 1 { bg } else { 0 };
        Dram {
            tm,
            banks: (0..nb).map(|_| Bank { epochs: VecDeque::new(), free: 0, cols: Calendar::new(1) }).collect(),
            chans: (0..ch)
                .map(|_| Channel {
                    acts_g: vec![Vec::new(); per_group],
                    rd_g: vec![Vec::new(); per_group],
                    wr_g: vec![Vec::new(); per_group],
                    ..Channel::default()
                })
                .collect(),
            bus: (0..ch).map(|_| Calendar::new(bw)).collect(),
            bus_rem: vec![0; ch],
            groups: (0..if tm.group_ccd() { ch * bg } else { 0 }).map(|_| Calendar::new(1)).collect(),
            floor: 0,
            stats: DramStats::default(),
            #[cfg(test)]
            peak_storage: 0,
            #[cfg(test)]
            columns: 0,
            #[cfg(test)]
            log: None,
            #[cfg(test)]
            last_act: 0,
            #[cfg(test)]
            wlog: None,
            cfg,
        }
    }

    /// Entries of every structure of the controller that can grow: row
    /// epochs, calendar bookings beyond the dense windows, activates, booked
    /// columns and posted writes. It must stay bounded by the traffic in
    /// flight, whatever the length of the run.
    #[cfg(test)]
    pub(crate) fn storage(&self) -> usize {
        let banks: usize = self.banks.iter().map(|b| b.epochs.len() + b.cols.far_entries()).sum();
        let chans: usize = self
            .chans
            .iter()
            .map(|c| {
                let g: usize = c.acts_g.iter().chain(&c.rd_g).map(Vec::len).sum::<usize>()
                    + c.wr_g.iter().map(Vec::len).sum::<usize>();
                c.acts.len() + c.rd.len() + c.wr.len() + c.write_q.len() + g
            })
            .sum();
        let cals: usize = self.bus.iter().chain(&self.groups).map(Calendar::far_entries).sum();
        banks + chans + cals
    }

    /// Decode an address into (channel, global bank index, row).
    #[inline]
    pub(crate) fn map(&self, addr: Addr) -> (usize, usize, u64) {
        let il = self.cfg.interleave_bytes.max(64) as u64;
        let channels = self.cfg.channels.max(1) as u64;
        let banks = self.cfg.banks.max(1) as u64;
        let bg = self.tm.bg as u64;
        // Banks of one group (the bank of a group is `bank * bg + group`).
        let bpg = banks / bg;
        let chunk = addr / il;
        let local = chunk / channels;
        // Consecutive chunks of a channel rotate through the bank groups.
        let (group, local) = (local % bg, local / bg);
        let chunks_per_row = (self.cfg.row_bytes as u64 / il).max(1);
        // Row-sized groups of a channel (and bank group); consecutive groups
        // rotate through the banks.
        let row_group = local / chunks_per_row;
        let row = row_group / bpg;
        let (ch, bank) = match self.cfg.mapping {
            DramMapping::Linear => (chunk % channels, row_group % bpg),
            // Offset by a hash of the row: two streams a fixed distance apart
            // do not persistently share a bank (digit-XOR folding cancels for
            // some distances, a multiplicative hash does not).
            DramMapping::BankHash => (chunk % channels, row_group.wrapping_add(mix(row)) % bpg),
            // The channel offset depends on every bit above the column
            // within a channel row, so it is constant over a row group
            // (sequential data still interleaves perfectly) and both maps
            // stay bijective.
            DramMapping::Wide => (
                (chunk % channels + mix(row_group ^ 0x632B_E59B_D9B4_E019) % channels) % channels,
                row_group.wrapping_add(mix(row)) % bpg,
            ),
        };
        let bank = bank * bg + group;
        (ch as usize, (ch * banks + bank) as usize, row)
    }

    /// Bank group of global bank `b` within its channel.
    #[inline]
    fn group(&self, b: usize) -> usize {
        (b % self.cfg.banks.max(1) as usize) % self.tm.bg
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

    /// Earliest activate >= `t` on channel `ch` (bank group `g`) that keeps
    /// tRRD (tRRD_L within the group) and tFAW against every activate booked
    /// around it (not only the latest ones: requests are not booked in time
    /// order) and avoids refreshes. Returns the cycle and whether a refresh
    /// delayed it.
    fn act_slot(&self, ch: usize, g: usize, t: Cycle) -> (Cycle, bool) {
        let (rrd, rrd_l, faw) = (self.tm.rrd, self.tm.rrd_l, self.tm.faw);
        let acts = &self.chans[ch].acts;
        let same: &[Cycle] = if self.tm.group_rrd() { &self.chans[ch].acts_g[g] } else { &[] };
        let mut c = self.refresh_ok(ch, t);
        let mut refreshed = c != t;
        // Each step moves to the next cycle at which a constraint lets go;
        // the first valid cycle is one of them.
        // Activates that can constrain `c` (tRRD may exceed tFAW in a
        // hand-written configuration).
        let win = faw.max(rrd);
        for _ in 0..4096 {
            let near = around(acts, c, win);
            // Activates of the group closer than tRRD_L.
            let near_g = around(same, c, rrd_l);
            if near.iter().all(|&a| a.abs_diff(c) >= rrd) && faw_ok(near, c, faw) && near_g.is_empty() {
                let r = self.refresh_ok(ch, c);
                if r == c {
                    return (c, refreshed);
                }
                refreshed = true;
                c = r;
                continue;
            }
            c = near
                .iter()
                .flat_map(|&a| [a + rrd, a + faw])
                .chain(near_g.iter().map(|&a| a + rrd_l))
                .filter(|&x| x > c)
                .min()
                .unwrap_or(c + 1);
        }
        let end = acts.last().map_or(c, |&a| a.max(c) + rrd.max(faw).max(rrd_l));
        (self.refresh_ok(ch, end), refreshed)
    }

    fn book_act(&mut self, ch: usize, g: usize, a: Cycle) {
        let insert = |acts: &mut Vec<Cycle>| {
            let i = acts.partition_point(|&x| x <= a);
            acts.insert(i, a);
        };
        insert(&mut self.chans[ch].acts);
        if self.tm.group_rrd() {
            insert(&mut self.chans[ch].acts_g[g]);
        }
    }

    /// Move a booked activate of channel `ch` (bank group `g`) from `from`
    /// to `to`.
    fn rebook_act(&mut self, ch: usize, g: usize, from: Cycle, to: Cycle) {
        let mv = |acts: &mut Vec<Cycle>| {
            if let Ok(i) = acts.binary_search(&from) {
                acts.remove(i);
            }
            let i = acts.partition_point(|&x| x <= to);
            acts.insert(i, to);
        };
        mv(&mut self.chans[ch].acts);
        if self.tm.group_rrd() {
            mv(&mut self.chans[ch].acts_g[g]);
        }
    }

    // ------------------------------------------------------------ columns

    /// When the newest epoch `e` of a bank closes under the page policy (or
    /// for a refresh).
    #[inline]
    fn policy_close(&self, e: &Epoch, col_len: Cycle) -> Cycle {
        let c = match self.cfg.page_policy {
            PagePolicy::Open => NONE,
            PagePolicy::Closed => (e.last_col + col_len).max(e.act + self.tm.ras).max(e.pre_ok),
            PagePolicy::Timeout => (e.last_col + col_len + self.tm.timeout).max(e.act + self.tm.ras).max(e.pre_ok),
        };
        c.min(e.limit)
    }

    /// End of the data of a column at `c` on channel `ch`: CL (CWL for a
    /// write) after the column, then the burst, or later where the bus is
    /// already booked (the slot [`Dram::column`] reserves for it).
    #[inline]
    fn data_end(&self, ch: usize, c: Cycle, write: bool, bu: Burst) -> Cycle {
        let start = c + self.tm.data_lat(write);
        (start + bu.xfer).max(self.bus[ch].amount_end(start, bu.units))
    }

    /// Earliest precharge after a column at `c`: tRTP after a read column,
    /// tWR after the end of a write's data on the bus.
    #[inline]
    fn pre_after(&self, ch: usize, c: Cycle, write: bool, bu: Burst) -> Cycle {
        if write {
            self.data_end(ch, c, true, bu) + self.tm.wr
        } else {
            c + self.tm.rtp
        }
    }

    /// Earliest free column slot of bank `b` at or after `from`, after the
    /// read/write turnaround of channel `ch`. Returns the slot and whether a
    /// turnaround delayed it.
    ///
    /// Each constraint (the bank's and the group's column calendars, the
    /// turnaround against the booked columns) maps `c` to the earliest cycle
    /// at or after it where that constraint holds, and the loop applies them
    /// until none moves `c`. It ends: `c` only grows, every move lands on
    /// the end of a booking (a calendar's booked span, a read column plus
    /// tRTW, the end of write data plus tWTR), of which there are finitely
    /// many, and past all of them every constraint holds.
    fn col_slot(&self, ch: usize, b: usize, from: Cycle, write: bool, bu: Burst) -> (Cycle, bool) {
        let Burst { len, .. } = bu;
        let s = &self.chans[ch];
        let (rtw, wtr) = (self.tm.rtw, self.tm.wtr);
        let g = self.group(b);
        let mut c = from;
        let mut turned = false;
        loop {
            c = self.banks[b].cols.first_span(c, len as u32);
            if self.tm.group_ccd() {
                // tCCD_L after every column of the bank group.
                let cg = self.groups[ch * self.tm.bg + g].first_span(c, self.tm.ccd_l as u32);
                if cg != c {
                    c = cg;
                    continue;
                }
            }
            // Every booked column has been issued: a write needs tRTW after
            // each earlier read, and each later read needs tWTR after its
            // data; a read likewise against the booked writes.
            let t = if write {
                // Skip to the first gap between booked reads that fits: a
                // read after the write needs tWTR after the end of its data,
                // taken as CWL plus the burst. (Reads are answered when they
                // are booked: one booked before this write keeps its slot
                // even where the bus delays the write's data past it, see
                // `check`. Moving the write past such reads instead made
                // the model slower and further from the reference.)
                let span = self.tm.cwl + bu.xfer + wtr;
                let mut t = c;
                let mut i = s.rd.partition_point(|&r| r + rtw <= t);
                while let Some(&r) = s.rd.get(i) {
                    if r >= t + span {
                        break;
                    }
                    t = t.max(r + rtw);
                    i += 1;
                }
                if self.tm.group_wtr() {
                    // Reads of the same bank group need tWTR_L after the
                    // data: move past every one closer than that.
                    let span_l = self.tm.cwl + bu.xfer + self.tm.wtr_l;
                    let rd = &s.rd_g[g];
                    let mut i = rd.partition_point(|&r| r + rtw <= t);
                    while let Some(&r) = rd.get(i) {
                        if r >= t + span_l {
                            break;
                        }
                        t = t.max(r + rtw);
                        i += 1;
                    }
                }
                t
            } else {
                // The writes with a column before c + tRTW: the latest end of
                // their data, plus tWTR, unless that is already past.
                let j = s.wr.partition_point(|&(w, _, _)| w < c + rtw);
                let mut t = match j.checked_sub(1).map(|i| s.wr[i].2 + wtr) {
                    Some(t) if t > c => t,
                    _ => c,
                };
                if self.tm.group_wtr() {
                    // tWTR_L after the writes of the same bank group.
                    let wr = &s.wr_g[g];
                    let j = wr.partition_point(|&(w, _, _)| w < c + rtw);
                    if let Some(tl) = j.checked_sub(1).map(|i| wr[i].2 + self.tm.wtr_l) {
                        t = t.max(tl);
                    }
                }
                t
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
        let units = bytes.max(1).saturating_mul(BUS_SCALE);
        let bu = Burst { len, xfer, units };
        let floor = self.floor;
        let g = self.group(b);
        // A write drained into idle time that began in the past still
        // issues no earlier than the floor (nothing is booked below it).
        let t = t.max(floor);
        self.banks[b].cols.set_floor(floor);
        self.bus[ch].set_floor(floor);
        if tm.group_ccd() {
            self.groups[ch * tm.bg + g].set_floor(floor);
        }
        // Forget what no request can observe any more.
        {
            let s = &mut self.chans[ch];
            let forget_acts = |acts: &mut Vec<Cycle>, win: Cycle| {
                let cut = floor.saturating_sub(win);
                if acts.first().is_some_and(|&a| a < cut) {
                    let k = acts.partition_point(|&a| a < cut);
                    acts.drain(..k);
                }
            };
            let forget_reads = |rd: &mut Vec<Cycle>| {
                if rd.first().is_some_and(|&r| r + tm.rtw <= floor) {
                    let k = rd.partition_point(|&r| r + tm.rtw <= floor);
                    rd.drain(..k);
                }
            };
            forget_acts(&mut s.acts, tm.faw.max(tm.rrd));
            forget_reads(&mut s.rd);
            // (The running maxima of the remaining writes may include the
            // forgotten ones; those ended before any request to come.)
            forget_writes(&mut s.wr, s.wr_span + tm.wtr, floor);
            if tm.group_rrd() {
                forget_acts(&mut s.acts_g[g], tm.rrd_l);
            }
            if tm.group_wtr() {
                forget_reads(&mut s.rd_g[g]);
                forget_writes(&mut s.wr_g[g], s.wr_span + tm.wtr_l, floor);
            }
            let bank = &mut self.banks[b];
            while bank.epochs.len() > 1 && bank.epochs[0].close <= floor {
                bank.forget_oldest(tm.rp);
            }
        }
        // A bank booked far ahead for later arrivals serves this one in an
        // idle stretch before them, if one fits, unless its row is open
        // when it arrives: then it is a row hit of that epoch first.
        let far = self.banks[b].epochs.back().is_some_and(|e| e.act > t.saturating_add(GAP_WAIT));
        let hit_first = far && self.row_open_at(b, row, t, len);
        let gap = if far && !hit_first { self.open_in_gap(ch, b, row, write, t, bu) } else { None };
        let c = match gap {
            Some(c) => c,
            None => match self.join(ch, b, row, write, t, bu) {
                Some(c) => c,
                None => match if hit_first { self.open_in_gap(ch, b, row, write, t, bu) } else { None } {
                    Some(c) => c,
                    None => self.open_row(ch, b, row, write, t, bu),
                },
            },
        };
        // (The slot `data_end` predicted when the column was chosen.)
        let done = self.bus[ch].reserve_amount(c + tm.data_lat(write), units);
        #[cfg(test)]
        if let Some(log) = self.log.as_mut() {
            let burst = c + tm.data_lat(write) + xfer;
            log.push(check::Cmd::Col { bank: b, at: c, done, burst, write, row, act: self.last_act });
        }
        let s = &mut self.chans[ch];
        if write {
            insert_write(&mut s.wr, c, done);
            if tm.group_wtr() {
                insert_write(&mut s.wr_g[g], c, done);
            }
            s.wr_span = s.wr_span.max(done - c);
        } else {
            let i = s.rd.partition_point(|&r| r <= c);
            s.rd.insert(i, c);
            if tm.group_wtr() {
                let rd = &mut s.rd_g[g];
                let i = rd.partition_point(|&r| r <= c);
                rd.insert(i, c);
            }
        }
        // Busy time at the bus bandwidth, carrying the fraction of a cycle.
        let cap = bus_cap(self.cfg.bytes_per_cycle).max(1) as u64;
        let units = bytes.max(1) as u64 * BUS_SCALE as u64 + self.bus_rem[ch];
        let busy = units / cap;
        self.bus_rem[ch] = units % cap;
        self.stats.bus_busy_cycles += busy;
        self.stats.bytes += bytes as u64;
        bump_channel(&mut self.stats.channel_busy_cycles, ch, self.chans.len(), busy);
        #[cfg(test)]
        {
            self.columns += 1;
            if self.columns.is_multiple_of(64) {
                self.peak_storage = self.peak_storage.max(self.storage());
            }
        }
        (c, done)
    }

    /// Whether an epoch of `row` in bank `b` has its row open at `t`
    /// (activated by then and not yet precharged).
    fn row_open_at(&self, b: usize, row: u64, t: Cycle, len: Cycle) -> bool {
        let ep = &self.banks[b].epochs;
        let n = ep.len();
        ep.iter().enumerate().any(|(k, e)| {
            e.row == row && e.act <= t && t < if k + 1 == n { self.policy_close(e, len) } else { e.close }
        })
    }

    /// Serve the access in an epoch of its row that is still open (or
    /// booked to open) when it arrives. Returns the column cycle.
    #[allow(clippy::too_many_arguments)]
    fn join(&mut self, ch: usize, b: usize, row: u64, write: bool, t: Cycle, bu: Burst) -> Option<Cycle> {
        let len = bu.len;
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
            let (c, turned) = self.col_slot(ch, b, t.max(e.act + self.tm.rcd), write, bu);
            let pre_ok = self.pre_after(ch, c, write, bu);
            let pre = (c + len).max(pre_ok);
            // An older epoch keeps its booked precharge: the younger ones
            // have answered their requests already.
            if pre > e.limit {
                continue;
            }
            if !newest && pre > e.close {
                // The row stays open longer, as a row-hit-first scheduler
                // serves a queued hit before the conflict: the younger epochs
                // move later, with their activates (tRRD / tFAW for later
                // bookings), unless one would then run into a refresh. The
                // requests those epochs already answered keep their times
                // (a latency-returning model cannot revise them; the
                // comparison with the cycle-level reference bounds the
                // error). The moved activates are not checked again against
                // the channel's other activates: refusing the moves that
                // would break tRRD or tFAW makes the model pessimistic (16
                // DDR4-3200 streams at half the bus with a third writes:
                // +34% read latency against the reference, from +13%), as
                // more requests then wait for a conflict.
                let d = pre - e.close;
                let ep = &self.banks[b].epochs;
                let fits = ep.range(k + 1..).all(|y| {
                    let busy = (y.last_col + len).max(y.pre_ok) + d;
                    busy <= y.limit && (y.close == NONE || y.close + d <= y.limit)
                });
                if !fits {
                    continue;
                }
                let g = self.group(b);
                let moved: Vec<Cycle> = ep.range(k + 1..).map(|y| y.act).collect();
                for a in moved {
                    self.rebook_act(ch, g, a, a + d);
                    #[cfg(test)]
                    if let Some(log) = self.log.as_mut() {
                        log.push(check::Cmd::Move { bank: b, from: a, to: a + d });
                    }
                }
                let ep = &mut self.banks[b].epochs;
                ep[k].close += d;
                for y in ep.range_mut(k + 1..) {
                    y.act += d;
                    y.last_col += d;
                    y.pre_ok += d;
                    if y.close != NONE {
                        y.close += d;
                    }
                }
            }
            #[cfg(test)]
            {
                self.last_act = e.act;
            }
            let e = &mut self.banks[b].epochs[k];
            e.last_col = e.last_col.max(c);
            e.pre_ok = e.pre_ok.max(pre_ok);
            e.served += 1;
            if reorder {
                self.stats.reordered_hits += 1;
            }
            self.reserve_col(ch, b, c, len);
            self.stats.row_hits += 1;
            self.stats.turnarounds += turned as u64;
            return Some(c);
        }
        None
    }

    /// Open `row` in a new epoch after the bank's newest one. Returns the
    /// column cycle.
    #[allow(clippy::too_many_arguments)]
    fn open_row(&mut self, ch: usize, b: usize, row: u64, write: bool, t: Cycle, bu: Burst) -> Cycle {
        let tm = self.tm;
        let len = bu.len;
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
                    close = t.max(l.act + tm.ras).max(l.last_col + len).max(l.pre_ok);
                    (close + tm.rp, true)
                };
                self.banks[b].epochs.back_mut().unwrap().close = close;
                r
            }
        };
        let mut refreshed = false;
        let g = self.group(b);
        let mut windows = 0;
        let (act, c, turned, pre_ok) = loop {
            let (act, r) = self.act_slot(ch, g, ready);
            refreshed |= r;
            let (c, turned) = self.col_slot(ch, b, act + tm.rcd, write, bu);
            let limit = self.refresh_limit(ch, act);
            let pre_ok = self.pre_after(ch, c, write, bu);
            if (c + len).max(pre_ok) <= limit {
                break (act, c, turned, pre_ok);
            }
            // A validated configuration fits a row cycle in every refresh
            // interval (`config::dram_row_cycle`); timings that do not
            // would retry forever: give up on the refresh instead.
            windows += 1;
            if windows >= MAX_REFRESH_WINDOWS {
                debug_assert!(false, "no refresh window fits the row cycle: t_refi is too short for the timings");
                break (act, c, turned, pre_ok);
            }
            // The column would run into the next refresh.
            ready = limit + tm.rp + tm.rfc;
            refreshed = true;
        };
        self.book_act(ch, g, act);
        self.note_act(b, act, row);
        let limit = self.refresh_limit(ch, act);
        let bank = &mut self.banks[b];
        bank.epochs.push_back(Epoch { row, opened_at: t, act, last_col: c, close: NONE, limit, pre_ok, served: 1 });
        if bank.epochs.len() > MAX_EPOCHS {
            bank.forget_oldest(tm.rp);
        }
        self.reserve_col(ch, b, c, len);
        if conflict {
            self.stats.row_conflicts += 1;
        } else {
            self.stats.row_misses += 1;
        }
        self.stats.turnarounds += turned as u64;
        self.stats.refresh_delays += refreshed as u64;
        c
    }

    /// Serve an access arriving at `t` while its bank is booked far ahead
    /// for accesses that arrived later: in an idle stretch between two of
    /// the bank's epochs, as a controller that saw it first would, instead
    /// of after all of them. Returns the column cycle, or None if no
    /// stretch before the bookings ahead fits a row cycle.
    #[allow(clippy::too_many_arguments)]
    fn open_in_gap(&mut self, ch: usize, b: usize, row: u64, write: bool, t: Cycle, bu: Burst) -> Option<Cycle> {
        let tm = self.tm;
        let len = bu.len;
        let g = self.group(b);
        for k in 0..self.banks[b].epochs.len() {
            let next = self.banks[b].epochs[k];
            if next.act <= t {
                continue;
            }
            // The previous row closes for this access as for any conflict
            // (only the newest epoch has no precharge booked yet); before
            // the oldest epoch remembered, the bank is precharged once the
            // forgotten ones are.
            let prev = k.checked_sub(1).map(|i| self.banks[b].epochs[i]);
            let pre = match prev {
                Some(prev) if t >= prev.close => prev.close,
                Some(prev) => t.max(prev.act + tm.ras).max(prev.last_col + len).max(prev.pre_ok),
                None => 0,
            };
            let from = match prev {
                Some(_) => (pre + tm.rp).max(t),
                None => self.banks[b].free.max(t),
            };
            if from.saturating_add(tm.ras + tm.rp) > next.act {
                continue;
            }
            let (act, refreshed) = self.act_slot(ch, g, from);
            let (c, turned) = self.col_slot(ch, b, act + tm.rcd, write, bu);
            debug_assert!(c > t);
            let pre_ok = self.pre_after(ch, c, write, bu);
            let close = (act + tm.ras).max(c + len).max(pre_ok);
            let limit = self.refresh_limit(ch, act);
            if close + tm.rp > next.act || close > limit {
                continue;
            }
            self.book_act(ch, g, act);
            self.note_act(b, act, row);
            let e = Epoch { row, opened_at: t, act, last_col: c, close, limit, pre_ok, served: 1 };
            let bank = &mut self.banks[b];
            if prev.is_some() {
                bank.epochs[k - 1].close = pre;
            }
            bank.epochs.insert(k, e);
            if bank.epochs.len() > MAX_EPOCHS {
                bank.forget_oldest(tm.rp);
            }
            self.reserve_col(ch, b, c, len);
            if prev.is_some() {
                self.stats.row_conflicts += 1;
            } else {
                self.stats.row_misses += 1;
            }
            self.stats.turnarounds += turned as u64;
            self.stats.refresh_delays += refreshed as u64;
            return Some(c);
        }
        None
    }

    /// Record an activate for the timing checker (tests only).
    #[inline(always)]
    #[allow(unused_variables)]
    fn note_act(&mut self, b: usize, act: Cycle, row: u64) {
        #[cfg(test)]
        {
            self.last_act = act;
            if let Some(log) = self.log.as_mut() {
                log.push(check::Cmd::Act { bank: b, at: act, row });
            }
        }
    }

    /// Book the column slot `c` of bank `b` (and of its bank group).
    #[inline]
    fn reserve_col(&mut self, ch: usize, b: usize, c: Cycle, len: Cycle) {
        self.banks[b].cols.reserve_span(c, len as u32);
        if self.tm.group_ccd() {
            let g = ch * self.tm.bg + self.group(b);
            self.groups[g].reserve_span(c, self.tm.ccd_l as u32);
        }
    }

    /// Read `bytes` at `addr` requested at `now`; returns completion cycle.
    pub fn access(&mut self, addr: Addr, bytes: u32, write: bool, now: Cycle) -> Cycle {
        if write {
            self.post(addr, bytes, now);
            return now + self.cfg.overhead as u64;
        }
        let half = self.cfg.overhead as u64 / 2;
        let ch = self.map(addr).0;
        if !self.chans[ch].write_q.is_empty() && self.reads_done(ch, now + half) {
            self.write_mode(ch, now + half);
        }
        let done = self.column(addr, bytes, false, now + half).1 + half;
        self.stats.reads += 1;
        bump_channel(&mut self.stats.channel_reads, ch, self.chans.len(), 1);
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
    ///
    /// Returns the cycle the write is accepted: at once while fewer than
    /// `write_queue` writes of its channel are still pending (queued, or
    /// booked with their data not yet on the bus), else when enough of
    /// them, the oldest booked first, have crossed the bus. The write-back buffers above wait for it
    /// (see `MemSystem::wb_accept`), so a stream of writes cannot run ahead
    /// of the bus.
    pub fn write(&mut self, addr: Addr, bytes: u32, now: Cycle) -> Cycle {
        let (ch, at) = self.post(addr, bytes, now);
        let cap = self.cfg.write_queue.max(1) as usize;
        // The booked writes in column order, with the running maximum of
        // their data ends: those before `first` are all on the bus.
        let c = &self.chans[ch];
        let first = c.wr.partition_point(|&(_, _, m)| m <= at);
        let booked = c.wr.len() - first;
        if booked + c.write_q.len() <= cap || booked == 0 {
            return now;
        }
        // Room once the oldest `pending - cap` of them have crossed it.
        let k = (booked + c.write_q.len() - cap).min(booked);
        c.wr[first + k - 1].2.max(now)
    }

    /// Post a write without asking when it is accepted (a flush of every
    /// dirty line at the end of a run): its channel and arrival.
    pub fn post(&mut self, addr: Addr, bytes: u32, now: Cycle) -> (usize, Cycle) {
        #[cfg(test)]
        if let Some(w) = self.wlog.as_mut() {
            w.push(addr);
        }
        self.stats.writes += 1;
        let ch = self.map(addr).0;
        bump_channel(&mut self.stats.channel_writes, ch, self.chans.len(), 1);
        let at = now + self.cfg.overhead as u64 / 2;
        self.chans[ch].write_q.push((addr, bytes, at));
        if self.reads_done(ch, at) || self.chans[ch].write_q.len() >= self.cfg.write_queue.max(1) as usize {
            self.write_mode(ch, at);
        }
        (ch, at)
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

    /// Serve every posted write now: one write-mode episode per channel that
    /// empties its queue (row-sorted, as in `write_mode`), starting no
    /// earlier than `now`. Returns the cycle the data of the last booked
    /// write (drained here or earlier) has crossed the bus, or `now` if
    /// that is earlier.
    pub fn drain_writes(&mut self, now: Cycle) -> Cycle {
        let mut end = now;
        for ch in 0..self.chans.len() {
            let mut batch = std::mem::take(&mut self.chans[ch].write_q);
            if batch.is_empty() {
                end = end.max(self.chans[ch].wr.last().map_or(0, |w| w.2));
                continue;
            }
            self.stats.write_drains += 1;
            batch.sort_by_key(|&(a, _, _)| {
                let (_, b, r) = self.map(a);
                (b, r)
            });
            for (a, bytes, t) in batch {
                self.column(a, bytes, true, t.max(now));
            }
            // The running maximum of the data ends of the channel's writes.
            end = end.max(self.chans[ch].wr.last().map_or(0, |w| w.2));
        }
        end
    }

    /// The statistics as of cycle `now`, with `channel_busy_ahead` filled:
    /// the data-bus cycles of each channel booked at or after `now`.
    pub fn snapshot(&self, now: Cycle) -> DramStats {
        let mut st = self.stats.clone();
        // The bus calendar counts 1 / BUS_SCALE bytes; its capacity per cycle
        // is `bus_cap` of those units.
        let cap = bus_cap(self.cfg.bytes_per_cycle).max(1) as u64;
        // Whole cycles, as the busy counters count them.
        st.channel_busy_ahead = self.bus.iter().map(|b| b.booked_from(now) / cap).collect();
        st
    }

    /// Forget all bookings (after functional warm-up) but keep the open rows.
    pub fn reset_timing(&mut self) {
        self.reset_timing_at(0);
    }

    /// [`Dram::reset_timing`] for a timeline that goes on at cycle `t` (a
    /// sampled run's next detailed window): the open rows were opened at
    /// `t`, so they are still open there.
    pub fn reset_timing_at(&mut self, t: Cycle) {
        let bw = bus_cap(self.cfg.bytes_per_cycle);
        let banks = self.cfg.banks.max(1) as usize;
        // The bookings of the old timeline are gone.
        #[cfg(test)]
        if let Some(log) = self.log.as_mut() {
            log.clear();
        }
        for i in 0..self.banks.len() {
            let row = self.banks[i].epochs.back().map(|e| e.row);
            #[cfg(test)]
            if let (Some(row), Some(log)) = (row, self.log.as_mut()) {
                log.push(check::Cmd::Open { bank: i, at: t, row });
            }
            let limit = self.refresh_limit(i / banks, t);
            let bank = &mut self.banks[i];
            bank.epochs.clear();
            bank.free = 0;
            bank.cols = Calendar::new(1);
            if let Some(row) = row {
                bank.epochs.push_back(Epoch {
                    row,
                    opened_at: t,
                    act: t,
                    last_col: t,
                    close: NONE,
                    limit,
                    pre_ok: t,
                    served: 0,
                });
            }
        }
        for c in self.chans.iter_mut() {
            c.acts.clear();
            c.rd.clear();
            c.wr.clear();
            c.wr_span = 0;
            for v in c.acts_g.iter_mut().chain(c.rd_g.iter_mut()) {
                v.clear();
            }
            for v in c.wr_g.iter_mut() {
                v.clear();
            }
            // Posted writes stay queued, but their arrival times belong to
            // the old timeline (a warm-up clock runs far ahead).
            for w in c.write_q.iter_mut() {
                w.2 = t;
            }
        }
        for c in self.bus.iter_mut() {
            *c = Calendar::new(bw);
        }
        for c in self.groups.iter_mut() {
            *c = Calendar::new(1);
        }
        self.floor = t;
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

    /// Sampled runs go on at their own cycle after a functional warm-up: a
    /// row the warm-up left open is still open there (it is not taken as
    /// opened at cycle 0 and closed by the page policy long ago).
    #[test]
    fn rows_kept_open_by_a_reset_are_open_where_the_timeline_goes_on() {
        let cfg = DramConfig { t_refi: 0, ..DramConfig::default() };
        let mut d = Dram::new(cfg);
        d.access(0, 64, false, 0);
        let same_row = (1..).map(|k: u64| k * 64).find(|&a| d.map(a) == d.map(0)).unwrap();
        d.reset_timing_at(5_000_000);
        let hits = d.stats.row_hits;
        d.access(same_row, 64, false, 5_000_000);
        assert_eq!(d.stats.row_hits, hits + 1, "a row hit on the row left open");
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

    /// Timings whose row cycle (activate, column, the wait before the
    /// precharge, precharge) does not fit between two refreshes are
    /// rejected: the controller could never place the access.
    #[test]
    fn row_cycles_longer_than_a_refresh_interval_are_rejected() {
        let check = |f: &dyn Fn(&mut DramConfig)| {
            let mut c = DramConfig::default();
            f(&mut c);
            let mut errs = Vec::new();
            crate::config::check_dram("mem.dram", &c, 64, &mut errs);
            crate::config::check_dram_clock("mem.dram", &c, 64, "freq_ghz", 3.0, &mut errs);
            errs
        };
        assert!(check(&|_| {}).is_empty());
        // t_refi = 23400, t_rfc = 1050: a column slot or precharge wait of
        // 20000 fits, 30000 does not (reads: tCCD, tRTP; writes: CWL, tWR).
        let long: [fn(&mut DramConfig); 4] = [
            |c: &mut DramConfig| c.t_ccd = 30_000,
            |c: &mut DramConfig| c.t_rtp = 30_000,
            |c: &mut DramConfig| c.t_wr = 30_000,
            |c: &mut DramConfig| c.t_cwl = 30_000,
        ];
        for set in long {
            let errs = check(&set);
            assert_eq!(errs.len(), 1, "{errs:?}");
            assert!(errs[0].contains("mem.dram.t_refi must be 0 (no refresh) or longer"), "{errs:?}");
        }
        let fits: [fn(&mut DramConfig); 5] = [
            |c: &mut DramConfig| c.t_ccd = 20_000,
            |c: &mut DramConfig| c.t_rtp = 20_000,
            |c: &mut DramConfig| c.t_wr = 20_000,
            |c: &mut DramConfig| c.t_cwl = 20_000,
            |c: &mut DramConfig| c.t_refi = 0,
        ];
        for set in fits {
            assert!(check(&set).is_empty());
        }
        // Without refresh the same timings are fine.
        assert!(check(&|c| (c.t_ccd, c.t_refi) = (30_000, 0)).is_empty());
        // The boundary: t_refi must exceed the row cycle.
        let c = DramConfig { t_ccd: 20_000, ..DramConfig::default() };
        let (row, burst) = crate::config::dram_row_cycle(&c, 64);
        assert_eq!(burst, 8);
        assert_eq!(row, 1050 + 42 + 20_000 + (30 + 8 + 45) + 42);
        assert!(!check(&|x| (x.t_ccd, x.t_refi) = (20_000, row as u32)).is_empty());
        assert!(check(&|x| (x.t_ccd, x.t_refi) = (20_000, row as u32 + 1)).is_empty());
        // Rounding to a slower core clock is checked too.
        let errs = {
            let c = DramConfig { t_ccd: 20_000, t_refi: row as u32 + 1, ..DramConfig::default() };
            let mut errs = Vec::new();
            crate::config::check_dram_clock("mem.dram", &c, 64, "freq_ghz", 0.1, &mut errs);
            errs
        };
        assert!(errs.iter().any(|e| e.contains("refresh interval")), "{errs:?}");
    }

    /// An unvalidated configuration whose row cycle cannot fit a refresh
    /// interval still completes the access (the refresh is ignored after
    /// a bounded number of retries) instead of looping forever; debug
    /// builds flag it.
    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "no refresh window fits"))]
    fn an_impossible_refresh_window_does_not_hang() {
        for write in [false, true] {
            let cfg = DramConfig { t_ccd: 30_000, t_wr: 30_000, ..DramConfig::default() };
            let mut d = Dram::new(cfg);
            let done = d.access(0, 64, write, 0);
            assert!(done < 1 << 40);
            d.access(1 << 20, 64, false, 10);
        }
    }

    /// Addresses of `n` different rows in the bank of address 0.
    fn same_bank(d: &Dram, n: usize) -> Vec<u64> {
        let (row, b0) = (d.cfg.row_bytes as u64, d.map(0).1);
        (0..).map(|k: u64| k * row).filter(|&a| d.map(a).1 == b0).take(n).collect()
    }

    /// A read that arrives while its bank is booked far ahead (for reads
    /// that arrived later, but were simulated first) is served in the idle
    /// time before those bookings, not after them; one booked only a little
    /// ahead still waits its turn, as before.
    #[test]
    fn reads_are_not_queued_behind_bookings_far_ahead() {
        let cfg = DramConfig { t_refi: 0, page_policy: PagePolicy::Open, ..DramConfig::default() };
        let mut d = Dram::new(cfg.clone());
        let rows = same_bank(&d, 4);
        let far = 100_000;
        let alone = Dram::new(cfg.clone()).access(rows[2], 64, false, 1000) - 1000;
        d.access(rows[0], 64, false, 0);
        d.access(rows[1], 64, false, far);
        d.access(rows[3], 64, false, far + 10);
        // Arrives at 1000: the bank is idle until `far`.
        let lat = d.access(rows[2], 64, false, 1000) - 1000;
        assert!(lat < 2 * alone, "latency {lat} (alone {alone})");
        assert!(d.access(rows[1], 64, false, far + 20) < far + 2000, "the bookings ahead are kept");
        // Bookings only a little ahead: served after them.
        let mut d = Dram::new(cfg);
        d.access(rows[0], 64, false, 0);
        let near = 1000 + GAP_WAIT / 2;
        let first = d.access(rows[1], 64, false, near);
        assert!(d.access(rows[2], 64, false, 1000) > first);
    }

    /// A conflict after a write waits for the write data (CWL + burst) and
    /// the write recovery tWR before the precharge; after a read only tRTP.
    #[test]
    fn precharge_waits_twr_after_writes_and_trtp_after_reads() {
        let cfg = DramConfig { t_refi: 0, t_ras: 0, page_policy: PagePolicy::Open, ..DramConfig::default() };
        let run = |first_write: bool| {
            let mut d = Dram::new(cfg.clone());
            let rows = same_bank(&d, 2);
            d.access(rows[0], 64, first_write, 0);
            d.access(rows[1], 64, false, 1)
        };
        let (after_write, after_read) = (run(true), run(false));
        let len = (cfg.t_ccd as u64).max(burst(&cfg));
        let w = cfg.t_cwl as u64 + burst(&cfg) + cfg.t_wr as u64;
        assert_eq!(after_write - after_read, w - len.max(cfg.t_rtp as u64));
        // 60 cycles at 3 GHz for the DDR4-3200 defaults (75 more than
        // without tWR, CWL and tRTP, where both cost the same).
        assert_eq!(after_write - after_read, 60);
        // tRTP alone: a read-read conflict precharges tRTP after the column.
        let slow = |rtp: u32| {
            let mut d = Dram::new(DramConfig { t_rtp: rtp, ..cfg.clone() });
            let rows = same_bank(&d, 2);
            d.access(rows[0], 64, false, 0);
            d.access(rows[1], 64, false, 1)
        };
        assert_eq!(slow(100) - slow(0), 100 - len);
    }

    /// Write data starts CWL after its column (not tCAS): a read to another
    /// bank right after a write waits for that data plus tWTR.
    #[test]
    fn write_data_follows_the_write_latency() {
        let base = DramConfig { t_refi: 0, ..DramConfig::default() };
        let run = |cwl: u32| {
            let mut d = Dram::new(DramConfig { t_cwl: cwl, ..base.clone() });
            let other = (1..).map(|k: u64| k * 8192).find(|&a| d.map(a).1 != d.map(0).1).unwrap();
            d.access(0, 64, true, 0);
            d.access(other, 64, false, 1)
        };
        assert_eq!(run(base.t_cas + 20) - run(base.t_cas), 20);
    }

    /// A row hit that overtakes a booked conflict keeps its row open longer
    /// and moves the younger epoch later together with its activate, so
    /// that later activates of the channel meet tRRD and tFAW against the
    /// activate where it now is.
    #[test]
    fn row_hits_that_overtake_a_conflict_move_its_activate() {
        let cfg = DramConfig { t_refi: 0, t_ras: 0, t_rtp: 0, page_policy: PagePolicy::Open, ..DramConfig::default() };
        let mut d = Dram::new(cfg);
        let rows = same_bank(&d, 2);
        let (ch, b, _) = d.map(rows[0]);
        d.access(rows[0], 64, false, 0);
        d.access(rows[1], 64, false, 1);
        let before = d.banks[b].epochs.back().copied().unwrap();
        // A hit to the first row whose column ends after that row's booked
        // precharge.
        d.access(rows[0] + 64, 64, false, 2);
        assert_eq!(d.stats.reordered_hits, 1);
        let after = d.banks[b].epochs.back().copied().unwrap();
        assert_eq!(after.row, before.row);
        assert!(after.act > before.act);
        assert!(d.chans[ch].acts.contains(&after.act) && !d.chans[ch].acts.contains(&before.act));
        // With a refresh due right after the conflict's column, the moved
        // epoch would run into it: the hit opens its row again instead.
        let mut d = Dram::new(DramConfig { t_refi: 0, ..d.cfg.clone() });
        d.access(rows[0], 64, false, 0);
        d.access(rows[1], 64, false, 1);
        let e = d.banks[b].epochs.back_mut().unwrap();
        e.limit = (e.last_col + 8).max(e.pre_ok);
        d.access(rows[0] + 64, 64, false, 2);
        assert_eq!((d.stats.reordered_hits, d.stats.row_conflicts), (0, 2));
    }

    /// The bus busy counters count transfers at the bus bandwidth exactly: a
    /// fractional transfer time is not rounded up per transfer.
    #[test]
    fn bus_busy_counters_are_exact() {
        // DDR4-3200 behind a 3 GHz core: 8.53 bytes per core cycle.
        let cfg = DramConfig::preset_named("ddr4-3200").unwrap().at_clock(3.0);
        let mut d = Dram::new(DramConfig { t_refi: 0, ..cfg.clone() });
        let n = 20_000u64;
        let mut last = 0;
        for i in 0..n {
            last = last.max(d.access(i * 64, 64, false, 0));
        }
        let cap = bus_cap(cfg.bytes_per_cycle) as u64;
        assert_eq!(d.stats.bus_busy_cycles, n * 64 * BUS_SCALE as u64 / cap);
        assert!(d.stats.bus_busy_cycles <= last, "{} busy cycles in {last}", d.stats.bus_busy_cycles);
        let util = d.stats.bus_busy_cycles as f64 / last as f64;
        assert!(util > 0.9, "{util}");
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
        let write_end = half + (base.t_rcd + base.t_cwl) as u64 + burst(&base);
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

    /// Quiet, open-page DRAM with four bank groups of four banks and a bus
    /// that moves a 64-byte burst in 4 cycles.
    fn grouped(ccd_l: u32, rrd_l: u32, wtr_l: u32) -> DramConfig {
        DramConfig {
            clock_ghz: 0.0,
            t_refi: 0,
            page_policy: PagePolicy::Open,
            banks: 16,
            bank_groups: 4,
            t_ccd: 4,
            t_ccd_l: ccd_l,
            t_rrd: 2,
            t_rrd_l: rrd_l,
            t_faw: 4,
            t_wtr: 6,
            t_wtr_l: wtr_l,
            bytes_per_cycle: 16.0,
            ..DramConfig::default()
        }
    }

    /// For the bank of address 0: an address in another bank of its group,
    /// and one in another group (address 0's own when there are no groups).
    fn group_partners(d: &Dram) -> (u64, u64) {
        let (il, b0) = (d.cfg.interleave_bytes as u64, d.map(0).1);
        let rows = (1..1u64 << 20).map(|k| k * il);
        let same = rows.clone().find(|&a| d.map(a).1 != b0 && d.group(d.map(a).1) == d.group(b0)).unwrap();
        let other = rows.clone().find(|&a| d.group(d.map(a).1) != d.group(b0)).unwrap_or(0);
        (same, other)
    }

    #[test]
    fn columns_within_a_bank_group_are_spaced_tccd_l() {
        // Rows open in three banks; then two row hits at the same time: in
        // the same bank group the second column waits tCCD_L, in another
        // group only the bus (tCCD_S = the 4-cycle burst).
        let run = |cfg: DramConfig, same_group: bool| {
            let mut d = Dram::new(cfg);
            let (same, other) = group_partners(&d);
            let b = if same_group { same } else { other };
            d.access(0, 64, false, 0);
            d.access(b, 64, false, 0);
            let t = 10_000;
            let a0 = d.access(64, 64, false, t);
            d.access(b + 64, 64, false, t) - a0
        };
        assert_eq!(run(grouped(10, 0, 0), true), 10, "same group: tCCD_L");
        assert_eq!(run(grouped(10, 0, 0), false), 4, "other group: tCCD_S");
        assert_eq!(run(DramConfig { bank_groups: 1, ..grouped(10, 0, 0) }, true), 4, "no bank groups");
        // Back-to-back hits to one bank: max(tCCD_L, burst).
        let mut d = Dram::new(grouped(10, 0, 0));
        d.access(0, 64, false, 0);
        let a = d.access(64, 64, false, 10_000);
        assert_eq!(d.access(128, 64, false, 10_000) - a, 10);
    }

    #[test]
    fn activates_within_a_bank_group_are_spaced_trrd_l() {
        // Two row misses at once to different banks: the activates are
        // tRRD_L apart in one group, tRRD_S apart across groups. A wide bus
        // keeps the data out of the way.
        let run = |cfg: DramConfig, same_group: bool| {
            let mut d = Dram::new(DramConfig { bytes_per_cycle: 64.0, t_ccd: 1, ..cfg });
            let (same, other) = group_partners(&d);
            let a0 = d.access(0, 64, false, 0);
            d.access(if same_group { same } else { other }, 64, false, 0) - a0
        };
        assert_eq!(run(grouped(0, 12, 0), true), 12);
        assert_eq!(run(grouped(0, 12, 0), false), 2);
        assert_eq!(run(DramConfig { bank_groups: 1, ..grouped(0, 12, 0) }, true), 2);
        let mut d = Dram::new(DramConfig { bytes_per_cycle: 64.0, ..grouped(0, 12, 0) });
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            d.access((x >> 24) & !63, 64, false, x % 20_000);
        }
        for g in d.chans[0].acts_g.iter() {
            assert!(g.windows(2).all(|w| w[1] - w[0] >= 12), "tRRD_L violated");
        }
    }

    #[test]
    fn reads_wait_twtr_l_after_write_data_of_their_bank_group() {
        // A write on an idle channel is issued at once; a read to another
        // bank right after it waits for the write data plus tWTR_L in the
        // write's group, plus tWTR_S in another group.
        let cfg = grouped(0, 0, 20);
        let run = |same_group: bool| {
            let mut d = Dram::new(cfg.clone());
            let (same, other) = group_partners(&d);
            d.access(0, 64, true, 0);
            d.access(if same_group { same } else { other }, 64, false, 1)
        };
        let half = cfg.overhead as u64 / 2;
        let write_end = half + (cfg.t_rcd + cfg.t_cwl) as u64 + burst(&cfg);
        let read = |wtr: u32| write_end + wtr as u64 + cfg.t_cas as u64 + burst(&cfg) + half;
        assert_eq!(run(true), read(cfg.t_wtr_l));
        assert_eq!(run(false), read(cfg.t_wtr));
    }

    #[test]
    fn equal_short_and_long_timings_change_only_the_address_mapping() {
        // With tCCD_L = tCCD_S etc. bank groups only change which bank an
        // address maps to: the same (bank, row) sequence completes at the
        // same cycles as without groups.
        let grp = DramConfig { mapping: DramMapping::Linear, bank_groups: 4, ..DramConfig::default() };
        let flat = DramConfig { bank_groups: 1, ..grp.clone() };
        let (mut dg, mut df) = (Dram::new(grp.clone()), Dram::new(flat.clone()));
        let il = grp.interleave_bytes as u64;
        let cpr = (grp.row_bytes as u64 / il).max(1);
        let banks = grp.banks as u64;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut t = 0;
        for i in 0..20_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let a = (x >> 30) & !63;
            // The address of the same bank, row and column without groups.
            let local = a / il;
            let (g, l2) = (local % 4, local / 4);
            let (col, rg) = (l2 % cpr, l2 / cpr);
            let (bank, row) = ((rg % (banks / 4)) * 4 + g, rg / (banks / 4));
            let flat_addr = ((row * banks + bank) * cpr + col) * il + a % il;
            assert_eq!(dg.map(a), df.map(flat_addr));
            t += x % 40;
            let w = i % 3 == 0;
            assert_eq!(dg.access(a, 64, w, t), df.access(flat_addr, 64, w, t), "request {i}");
        }
        assert_eq!(dg.stats, df.stats);
    }

    #[test]
    fn bank_group_mapping_is_a_bijection_and_rotates_groups() {
        for mapping in [DramMapping::Linear, DramMapping::BankHash, DramMapping::Wide] {
            let cfg = DramConfig { mapping, channels: 2, bank_groups: 4, ..DramConfig::default() };
            let d = Dram::new(cfg.clone());
            let il = cfg.interleave_bytes as u64;
            let mut seen = std::collections::HashSet::new();
            for chunk in 0..1u64 << 14 {
                let (ch, b, row) = d.map(chunk * il);
                assert!(seen.insert((ch, b, row, (chunk / 2 / 4) % (cfg.row_bytes as u64 / il))), "{mapping:?}");
            }
            // Consecutive chunks of a channel are in consecutive groups.
            let groups: Vec<usize> = (0..8u64).map(|k| d.group(d.map(k * 2 * il).1)).collect();
            assert_eq!(groups, [0, 1, 2, 3, 0, 1, 2, 3], "{mapping:?}");
        }
    }

    #[test]
    fn timings_follow_the_core_clock() {
        // The defaults count cycles of 3 GHz: at 3 GHz they are unchanged,
        // at 6 GHz every timing doubles and the bus moves half the bytes per
        // cycle, at 4 GHz they are rounded up.
        let cfg = DramConfig::default();
        assert_eq!(cfg.at_clock(3.0), DramConfig { clock_ghz: 0.0, ..cfg.clone() });
        let fast = cfg.at_clock(6.0);
        assert_eq!((fast.t_cas, fast.t_rcd, fast.t_ras, fast.t_refi, fast.overhead), (84, 84, 192, 46_800, 60));
        assert_eq!((fast.bytes_per_cycle, fast.clock_ghz), (4.0, 0.0));
        let c4 = cfg.at_clock(4.0);
        assert_eq!((c4.t_cas, c4.t_rrd, c4.t_wtr, c4.page_timeout), (56, 20, 30, 640));
        assert_eq!(fast.at_clock(1.0), fast, "converted keys are core cycles");
        let legacy = DramConfig { clock_ghz: 0.0, ..cfg.clone() };
        assert_eq!(legacy.at_clock(6.0), legacy, "clock_ghz = 0: core cycles");
        // An idle row miss: overhead (split in two halves) + tRCD + tCAS +
        // burst, the same time at every clock up to the rounding of the
        // halves.
        for (ghz, expect) in [(1.5, 7 + 21 + 21 + 4 + 7), (3.0, 122), (6.0, 30 + 84 + 84 + 16 + 30)] {
            let quiet = DramConfig { t_refi: 0, ..cfg.clone() }.at_clock(ghz);
            assert_eq!(Dram::new(quiet).access(0, 64, false, 0), expect, "{ghz} GHz");
        }
    }

    #[test]
    fn fractional_bus_rates_keep_their_bandwidth() {
        // 6.4 bytes per cycle (DDR5-4800 behind a 3 GHz core): a long
        // stream of row hits moves 6.4 bytes per cycle, not 6.
        let cfg = DramConfig {
            t_refi: 0,
            bytes_per_cycle: 6.4,
            t_ccd: 1,
            page_policy: PagePolicy::Open,
            ..Default::default()
        };
        let mut d = Dram::new(cfg);
        let mut last = 0;
        let n = 4000u64;
        for i in 0..n {
            last = last.max(d.access(i * 64, 64, false, 0));
        }
        let bw = (n * 64) as f64 / last as f64;
        assert!(bw > 6.3 && bw <= 6.4 + 1e-9, "{bw} B/cycle");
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

#[cfg(test)]
#[path = "dram_check.rs"]
pub(crate) mod check;
