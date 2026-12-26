//! The custom units of a CPU core: instances, argument registers, call
//! bookkeeping, the per-hart dynamic-timing ring and statistics.
//!
//! The frontend of each hart executes `cx` functionally, in program order,
//! through its core's [`CustomPort`]. A call records its timing (latency,
//! occupancy and, for `mem = "cached"` units, the cache lines it touched) in
//! the calling hart's ring under the instruction's sequence number; the
//! timing model reads it back when the micro-op issues
//! ([`crate::isa::Frontend::custom_timing`]). Nothing here runs unless a
//! configuration has custom units.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{CustomMem, CustomUnit, CustomUnitImpl, CxCall, CxReply, CxTiming, UnitMemory, Units};
use crate::config::SimConfig;
use crate::mem::GuestMemory;
use crate::stats::CustomUnitStats;
use crate::types::{SimError, SimResult};

/// System call number of `SIMPIPE_CX` (RISC-V and x86-64): `a0` = slot,
/// `a1` = function, `a2`/`a3` = the `rs1`/`rs2` values; returns `rd`, or
/// `-ENODEV` for an empty slot.
pub const SIMPIPE_CX: u64 = 0x5170;

/// Entries of a hart's timing ring (custom ops in flight before the timing
/// falls back to the static values).
pub const RING_ENTRIES: usize = 1024;

/// Most distinct cache lines one call records; the rest of its bytes are
/// charged as port bandwidth.
pub const MAX_CALL_LINES: usize = 256;

/// Line addresses a hart's ring holds (a circular buffer).
const RING_LINES: usize = 1 << 15;

/// Bytes per cycle of the unit's memory port beyond the recorded lines,
/// when `mem_bytes_per_cycle` is 0.
const DEFAULT_PORT_BYTES: f64 = 64.0;

#[derive(Clone, Copy)]
struct RingEntry {
    seq: u64,
    timing: CxTiming,
    /// Index of the first line in the line buffer (monotonic).
    line_start: u64,
    n_lines: u16,
}

const EMPTY_ENTRY: RingEntry = RingEntry {
    seq: u64::MAX,
    timing: CxTiming { latency: 0, busy: 0, mem_floor: 0, blocking: false },
    line_start: 0,
    n_lines: 0,
};

/// The dynamic timing of a hart's recent custom ops, keyed by sequence number.
struct Ring {
    entries: Box<[RingEntry]>,
    lines: Box<[u64]>,
    /// Lines pushed so far.
    head: u64,
}

impl Ring {
    fn new() -> Box<Ring> {
        Box::new(Ring {
            entries: vec![EMPTY_ENTRY; RING_ENTRIES].into_boxed_slice(),
            lines: vec![0; RING_LINES].into_boxed_slice(),
            head: 0,
        })
    }

    fn push(&mut self, seq: u64, timing: CxTiming, lines: &[u64]) {
        let line_start = self.head;
        for &l in lines {
            self.lines[(self.head as usize) & (RING_LINES - 1)] = l;
            self.head += 1;
        }
        self.entries[(seq as usize) & (RING_ENTRIES - 1)] =
            RingEntry { seq, timing, line_start, n_lines: lines.len() as u16 };
    }

    fn get(&self, seq: u64, out: &mut Vec<u64>) -> Option<CxTiming> {
        let e = &self.entries[(seq as usize) & (RING_ENTRIES - 1)];
        // A newer op took the slot, or newer lines overwrote this op's.
        if e.seq != seq || self.head - e.line_start > RING_LINES as u64 {
            return None;
        }
        out.extend((0..e.n_lines as u64).map(|k| self.lines[((e.line_start + k) as usize) & (RING_LINES - 1)]));
        Some(e.timing)
    }
}

struct Slot {
    unit: CustomUnit,
    imp: Box<dyn CustomUnitImpl>,
    stats: CustomUnitStats,
    /// Harts with queued operations since their last flush.
    pending: Vec<bool>,
}

impl Slot {
    /// Cycles a unit is occupied by an operation of compute latency `lat`
    /// (the rule of [`crate::cpu::FuTable`] for the static timing).
    fn occupancy(&self, lat: u32) -> u32 {
        match (self.unit.interval, self.unit.pipelined) {
            (0, true) => 1,
            (0, false) => lat,
            (i, _) => i,
        }
    }
}

/// The custom units of one core (shared by its harts through a
/// [`CustomPort`]).
pub struct CoreUnits {
    core: u32,
    line_bytes: u64,
    slots: [Option<Slot>; 4],
    /// `cx.setarg` registers: [hart][slot][n].
    args: Vec<[[u64; 8]; 4]>,
    /// Timing ring of every hart (allocated at its first call).
    rings: Vec<Option<Box<Ring>>>,
    /// Scratch line lists of a call (reads, writes).
    reads: Vec<u64>,
    writes: Vec<u64>,
}

/// A core's custom units, as the frontends of its harts hold them (a cheap
/// clone: one `Arc`).
#[derive(Clone)]
pub struct CustomPort(pub(crate) Arc<Mutex<CoreUnits>>);

impl std::fmt::Debug for CustomPort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CustomPort")
    }
}

/// [`UnitMemory`] over a hart's guest memory (no decode cache to keep
/// coherent: system calls and the end of a run).
pub struct GuestUnitMemory<'a>(pub &'a mut GuestMemory);

impl UnitMemory for GuestUnitMemory<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        self.0.read_bytes(addr, out);
        if self.0.has_fault() {
            Err(addr)
        } else {
            Ok(())
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        self.0.write_bytes(addr, data);
        if self.0.has_fault() {
            Err(addr)
        } else {
            Ok(())
        }
    }
}

/// A [`UnitMemory`] that counts the bytes of a call and records the distinct
/// cache lines it reads and writes.
struct Recorder<'a> {
    inner: &'a mut dyn UnitMemory,
    line_bytes: u64,
    record: bool,
    reads: &'a mut Vec<u64>,
    writes: &'a mut Vec<u64>,
    read_bytes: u64,
    write_bytes: u64,
    /// Bytes on lines beyond [`MAX_CALL_LINES`].
    rest_bytes: u64,
}

impl Recorder<'_> {
    fn note(&mut self, addr: u64, len: usize, write: bool) {
        if !self.record || len == 0 {
            return;
        }
        let lb = self.line_bytes;
        let first = addr & !(lb - 1);
        let last = addr.wrapping_add(len as u64 - 1) & !(lb - 1);
        let mut line = first;
        loop {
            let seen = {
                let list: &Vec<u64> = if write { self.writes } else { self.reads };
                list.last() == Some(&line) || list.contains(&line)
            };
            if !seen {
                if self.reads.len() + self.writes.len() < MAX_CALL_LINES {
                    if write {
                        self.writes.push(line);
                    } else {
                        self.reads.push(line);
                    }
                } else {
                    let lo = line.max(addr);
                    let hi = (line.wrapping_add(lb)).min(addr.wrapping_add(len as u64));
                    self.rest_bytes += hi.wrapping_sub(lo);
                }
            }
            if line == last {
                break;
            }
            line = line.wrapping_add(lb);
        }
    }
}

impl UnitMemory for Recorder<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        self.read_bytes += out.len() as u64;
        self.note(addr, out.len(), false);
        self.inner.read(addr, out)
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        self.write_bytes += data.len() as u64;
        self.note(addr, data.len(), true);
        self.inner.write(addr, data)
    }
}

/// What a recorded call or flush touched.
struct Traffic {
    read_bytes: u64,
    write_bytes: u64,
    rest_bytes: u64,
}

impl CoreUnits {
    /// The units of core `core` with `harts` hardware threads. `python:`
    /// units need a provider in `units`.
    pub fn new(cfg: &SimConfig, core: u32, harts: usize, units: &Units) -> SimResult<CoreUnits> {
        let mut slots: [Option<Slot>; 4] = Default::default();
        for u in &cfg.custom.units {
            let imp = if u.impl_.starts_with("builtin:") {
                super::builtin_cpu_unit(u, core)?
            } else {
                match &units.0 {
                    Some(p) => p.cpu_unit(u, core)?,
                    None => return Err(missing_provider(u)),
                }
            };
            let stats = CustomUnitStats {
                core,
                name: u.name.clone(),
                slot: u.slot,
                impl_: u.impl_.clone(),
                ..Default::default()
            };
            slots[u.slot as usize & 3] = Some(Slot { unit: u.clone(), imp, stats, pending: vec![false; harts] });
        }
        Ok(CoreUnits {
            core,
            line_bytes: (cfg.mem.l1d.line_bytes.max(2) as u64).next_power_of_two(),
            slots,
            args: vec![[[0; 8]; 4]; harts],
            rings: (0..harts).map(|_| None).collect(),
            reads: Vec::new(),
            writes: Vec::new(),
        })
    }

    fn slot(&mut self, slot: u8, pc: u64) -> SimResult<&mut Slot> {
        let names: Vec<String> =
            self.slots.iter().flatten().map(|s| format!("{} (slot {})", s.unit.name, s.unit.slot)).collect();
        self.slots[slot as usize & 3].as_mut().ok_or_else(|| SimError::Unsupported {
            pc,
            what: format!(
                "custom instruction: no custom unit in slot {slot} (configured: {})",
                if names.is_empty() { "none".to_string() } else { names.join(", ") }
            ),
        })
    }

    fn grow(&mut self, hart: usize) {
        if hart >= self.args.len() {
            self.args.resize(hart + 1, [[0; 8]; 4]);
            self.rings.resize_with(hart + 1, || None);
            for s in self.slots.iter_mut().flatten() {
                s.pending.resize(hart + 1, false);
            }
        }
    }

    /// `cx.setarg.<slot> rs1, n`: argument register `n` of `hart`.
    pub fn setarg(&mut self, hart: u32, slot: u8, n: u8, value: u64) {
        self.grow(hart as usize);
        self.args[hart as usize][slot as usize & 3][n as usize & 7] = value;
    }

    /// Run `f` on the slot's implementation through a [`Recorder`] over
    /// `mem`, returning its result and the traffic.
    fn recorded<T>(
        &mut self,
        slot: u8,
        mem: &mut dyn UnitMemory,
        f: impl FnOnce(&mut dyn CustomUnitImpl, &mut dyn UnitMemory) -> Result<T, String>,
    ) -> (Result<T, String>, Traffic) {
        let mut reads = std::mem::take(&mut self.reads);
        let mut writes = std::mem::take(&mut self.writes);
        reads.clear();
        writes.clear();
        let s = self.slots[slot as usize & 3].as_mut().expect("slot checked");
        let mut rec = Recorder {
            inner: mem,
            line_bytes: self.line_bytes,
            record: s.unit.mem == CustomMem::Cached,
            reads: &mut reads,
            writes: &mut writes,
            read_bytes: 0,
            write_bytes: 0,
            rest_bytes: 0,
        };
        let r = f(s.imp.as_mut(), &mut rec);
        let t = Traffic { read_bytes: rec.read_bytes, write_bytes: rec.write_bytes, rest_bytes: rec.rest_bytes };
        self.reads = reads;
        self.writes = writes;
        (r, t)
    }

    /// The timing of an operation of compute latency `lat` and occupancy
    /// `busy` with traffic `t` (and the reply's own byte count).
    fn timing(&self, slot: u8, lat: u32, busy: Option<u32>, t: &Traffic, reply_bytes: u64) -> CxTiming {
        let s = self.slots[slot as usize & 3].as_ref().expect("slot checked");
        let u = &s.unit;
        let bw = if u.mem_bytes_per_cycle > 0.0 { u.mem_bytes_per_cycle } else { 0.0 };
        let cycles = |bytes: u64, per: f64| -> u32 { ((bytes as f64) / per).ceil().min(u32::MAX as f64) as u32 };
        let mut latency = lat.max(1);
        let mut mem_floor = 0;
        match u.mem {
            CustomMem::Bandwidth => {
                if bw > 0.0 {
                    let bytes = (t.read_bytes + t.write_bytes).max(reply_bytes);
                    latency = latency.saturating_add(cycles(bytes, bw));
                }
            }
            CustomMem::Cached => {
                if bw > 0.0 {
                    mem_floor = cycles(t.read_bytes, bw);
                }
                if t.rest_bytes > 0 {
                    latency =
                        latency.saturating_add(cycles(t.rest_bytes, if bw > 0.0 { bw } else { DEFAULT_PORT_BYTES }));
                }
            }
        }
        let busy = busy.unwrap_or_else(|| s.occupancy(latency)).max(1);
        CxTiming { latency, busy, mem_floor, blocking: !u.pipelined }
    }

    fn record(&mut self, hart: u32, seq: Option<u64>, timing: CxTiming) {
        let Some(seq) = seq else { return };
        let mut lines = std::mem::take(&mut self.reads);
        lines.extend(self.writes.iter().map(|&w| w | 1));
        let ring = self.rings[hart as usize].get_or_insert_with(Ring::new);
        ring.push(seq, timing, &lines);
        self.reads = lines;
    }

    /// `cx.<slot>.<func> rd, rs1, rs2` by `hart` at `pc`: returns `rd`.
    /// `seq` (none for the `SIMPIPE_CX` system call) keys the dynamic
    /// timing.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &mut self,
        hart: u32,
        slot: u8,
        func: u8,
        rs1: u64,
        rs2: u64,
        pc: u64,
        seq: Option<u64>,
        mem: &mut dyn UnitMemory,
    ) -> SimResult<u64> {
        self.grow(hart as usize);
        self.slot(slot, pc)?;
        let c = CxCall {
            func,
            rs1,
            rs2,
            args: self.args[hart as usize][slot as usize & 3],
            core: self.core,
            hart,
            pc,
            seq: seq.unwrap_or(u64::MAX),
        };
        let (r, t) = self.recorded(slot, mem, |imp, m| imp.call(&c, m));
        let s = self.slots[slot as usize & 3].as_mut().expect("slot checked");
        let reply: CxReply = r.map_err(|message| SimError::Component { unit: s.unit.name.clone(), pc, message })?;
        let lat = reply.latency.unwrap_or(s.unit.latency);
        s.stats.calls += 1;
        *s.stats.func_calls.entry(func).or_insert(0) += 1;
        if reply.queued {
            s.stats.queued += 1;
            s.pending[hart as usize] = true;
        } else {
            // A non-queued op completes the hart's queued ones first.
            s.pending[hart as usize] = false;
        }
        let timing = self.timing(slot, lat, reply.busy, &t, reply.mem_bytes);
        let s = self.slots[slot as usize & 3].as_mut().expect("slot checked");
        s.stats.busy_cycles += timing.busy as u64;
        self.record(hart, seq, timing);
        Ok(reply.rd)
    }

    /// `cx.fence.<slot>` by `hart`: complete its queued operations.
    pub fn fence(&mut self, hart: u32, slot: u8, pc: u64, seq: Option<u64>, mem: &mut dyn UnitMemory) -> SimResult<()> {
        self.grow(hart as usize);
        self.slot(slot, pc)?;
        let (r, t) = self.recorded(slot, mem, |imp, m| imp.flush(hart, m));
        let s = self.slots[slot as usize & 3].as_mut().expect("slot checked");
        r.map_err(|message| SimError::Component { unit: s.unit.name.clone(), pc, message })?;
        s.stats.flushes += 1;
        s.pending[hart as usize] = false;
        let lat = s.unit.latency;
        let timing = self.timing(slot, lat, None, &t, 0);
        self.record(hart, seq, timing);
        Ok(())
    }

    /// Complete every queued operation of `hart` (its program exit, the end
    /// of the run). `pc` names the place in errors.
    pub fn flush_hart(&mut self, hart: u32, pc: u64, mem: &mut dyn UnitMemory) -> SimResult<()> {
        self.grow(hart as usize);
        for k in 0..4u8 {
            if self.slots[k as usize].is_none() {
                continue;
            }
            let (r, _) = self.recorded(k, mem, |imp, m| imp.flush(hart, m));
            let s = self.slots[k as usize].as_mut().expect("slot checked");
            r.map_err(|message| SimError::Component { unit: s.unit.name.clone(), pc, message })?;
            if std::mem::take(&mut s.pending[hart as usize]) {
                s.stats.flushes += 1;
            }
        }
        Ok(())
    }

    /// The dynamic timing of `hart`'s custom op `seq` (see
    /// [`crate::isa::Frontend::custom_timing`]). A miss counts as a timing
    /// fallback of the slot's unit.
    pub fn timing_of(&mut self, hart: u32, slot: u8, seq: u64, lines: &mut Vec<u64>) -> Option<CxTiming> {
        lines.clear();
        let t = self.rings.get(hart as usize).and_then(|r| r.as_ref()).and_then(|r| r.get(seq, lines));
        if t.is_none() {
            lines.clear();
            if let Some(s) = self.slots[slot as usize & 3].as_mut() {
                s.stats.timing_fallbacks += 1;
            }
        }
        t
    }

    /// Slots whose unit serializes (`serialize`), one bit per slot.
    pub fn serialize_mask(&self) -> u8 {
        self.slots.iter().flatten().filter(|s| s.unit.serialize).fold(0, |m, s| m | 1 << (s.unit.slot & 3))
    }

    /// Whether slot `slot` has a unit.
    pub fn has_slot(&self, slot: u64) -> bool {
        slot < 4 && self.slots[slot as usize].is_some()
    }

    /// Statistics of every unit, in slot order.
    pub fn stats(&self) -> Vec<CustomUnitStats> {
        self.slots.iter().flatten().map(|s| s.stats.clone()).collect()
    }

    /// Clear the statistics (after fast-forward and warm-up).
    pub fn reset_stats(&mut self) {
        for s in self.slots.iter_mut().flatten() {
            let fresh = CustomUnitStats {
                core: s.stats.core,
                name: s.stats.name.clone(),
                slot: s.stats.slot,
                impl_: s.stats.impl_.clone(),
                ..Default::default()
            };
            s.stats = fresh;
        }
    }

    /// Host-side summaries of the implementations, by unit name.
    pub fn reports(&self) -> BTreeMap<String, serde_json::Value> {
        self.slots.iter().flatten().filter_map(|s| s.imp.report().map(|r| (s.unit.name.clone(), r))).collect()
    }
}

impl CustomPort {
    /// The custom units of core `core` (none if the configuration has no
    /// units).
    pub fn for_core(cfg: &SimConfig, core: u32, harts: usize, units: &Units) -> SimResult<Option<CustomPort>> {
        if cfg.custom.units.is_empty() {
            return Ok(None);
        }
        Ok(Some(CustomPort(Arc::new(Mutex::new(CoreUnits::new(cfg, core, harts, units)?)))))
    }

    /// Lock the units (never poisoned: a panic inside a unit ends the run).
    pub fn lock(&self) -> MutexGuard<'_, CoreUnits> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Give a functional-only run (`simpipe exec`, Python's `execute`) the
/// custom units of `cfg`: the frontend is hart 0 of core 0. Returns the
/// port to finish the run with ([`finish_functional`]), none without units.
pub fn attach_functional(
    fe: &mut dyn crate::isa::Frontend,
    cfg: &SimConfig,
    units: &Units,
) -> SimResult<Option<CustomPort>> {
    let port = CustomPort::for_core(cfg, 0, 1, units)?;
    if let Some(p) = &port {
        fe.attach_custom(p.clone(), 0);
    }
    Ok(port)
}

/// Complete the queued operations of a functional-only run (see
/// [`attach_functional`]).
pub fn finish_functional(port: Option<&CustomPort>, fe: &mut dyn crate::isa::Frontend) -> SimResult<()> {
    match port {
        Some(p) => {
            let pc = fe.pc();
            p.lock().flush_hart(0, pc, &mut GuestUnitMemory(fe.memory()))
        }
        None => Ok(()),
    }
}

/// The error of a `python:` unit without a provider.
pub(crate) fn missing_provider(u: &CustomUnit) -> SimError {
    SimError::Config(format!(
        "custom unit `{}` ({}) needs Python components: run it from Python with python_components=True, or \
         enable Python mode (simpipe python enable / app Settings)",
        u.name, u.impl_
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_returns_an_entry_until_it_is_overwritten() {
        let mut r = Ring::new();
        let t = CxTiming { latency: 7, busy: 2, mem_floor: 0, blocking: false };
        r.push(5, t, &[0x40, 0x81]);
        let mut out = Vec::new();
        assert_eq!(r.get(5, &mut out), Some(t));
        assert_eq!(out, vec![0x40, 0x81]);
        out.clear();
        assert_eq!(r.get(6, &mut out), None);
        r.push(5 + RING_ENTRIES as u64, t, &[]);
        assert_eq!(r.get(5, &mut out), None);
        // Lines overwritten by newer calls.
        let mut r = Ring::new();
        r.push(1, t, &[0x40]);
        for k in 0..(RING_LINES / MAX_CALL_LINES) as u64 {
            r.push(2 + k, t, &[0x80; MAX_CALL_LINES]);
        }
        assert_eq!(r.get(1, &mut out), None);
    }

    #[test]
    fn the_recorder_keeps_distinct_lines_reads_first() {
        struct Flat(Vec<u8>);
        impl UnitMemory for Flat {
            fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
                out.copy_from_slice(&self.0[addr as usize..addr as usize + out.len()]);
                Ok(())
            }
            fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
                self.0[addr as usize..addr as usize + data.len()].copy_from_slice(data);
                Ok(())
            }
        }
        let mut m = Flat(vec![0; 1 << 16]);
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        let mut rec = Recorder {
            inner: &mut m,
            line_bytes: 64,
            record: true,
            reads: &mut reads,
            writes: &mut writes,
            read_bytes: 0,
            write_bytes: 0,
            rest_bytes: 0,
        };
        let mut b = [0u8; 100];
        rec.read(60, &mut b).unwrap();
        rec.read(0, &mut b[..8]).unwrap();
        rec.write(128, &b[..4]).unwrap();
        assert_eq!((rec.read_bytes, rec.write_bytes, rec.rest_bytes), (108, 4, 0));
        assert_eq!(reads, vec![0, 64, 128]);
        assert_eq!(writes, vec![128]);
        // Past the line cap the bytes are counted, not recorded.
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        let mut rec = Recorder {
            inner: &mut m,
            line_bytes: 64,
            record: true,
            reads: &mut reads,
            writes: &mut writes,
            read_bytes: 0,
            write_bytes: 0,
            rest_bytes: 0,
        };
        let mut big = vec![0u8; 64 * (MAX_CALL_LINES + 4)];
        rec.read(0, &mut big).unwrap();
        assert_eq!(rec.rest_bytes, 64 * 4);
        assert_eq!(reads.len(), MAX_CALL_LINES);
    }
}
