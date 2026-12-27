//! A crossbar between requester caches (for example the per-CU L1s of the
//! GPU) and the address-interleaved slices of the next cache level.
//!
//! Every requester and every slice has one port into the request network
//! and one into the response network. A port moves `port_bytes` bytes per
//! cycle (0 = unlimited), and a packet takes `latency` cycles from the
//! source port to the destination port. A packet of `b` bytes therefore
//! needs `ceil(b / port_bytes)` cycles on each of its two ports; packets
//! share a port byte by byte in the order they are simulated. With no
//! contention a packet sent at `t` arrives at `t + latency + ceil(b /
//! port_bytes) - 1`.
//!
//! Packet sizes: a read request carries one control word (`CTRL_BYTES`); a
//! read response and a write request carry the line or sector. Writes are
//! posted (no response). An atomic request carries the control word and its
//! operands (one per lane, two for compare-and-swap); its response carries
//! the old values of a returning atomic, or only an acknowledgement
//! (`CTRL_BYTES`) for one without a result. A packet is at least
//! `CTRL_BYTES` long.
//!
//! The slice of an address is `(addr / interleave_bytes) mod slices`. Each
//! slice indexes its sets with the slice-select digits removed, so the
//! slices together hold as many distinct lines as one cache of their total
//! size would.

use super::cache::{AccessKind, MemSystem};
use super::calendar::Calendar;
use crate::types::{Addr, Cycle};
use serde::{Deserialize, Serialize};

/// Bytes of a request without data (address and command).
pub const CTRL_BYTES: u32 = 8;

/// Shape of a [`Crossbar`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct XbarConfig {
    /// Cycles a packet takes from its source port to its destination port.
    pub latency: u32,
    /// Bytes each port moves per cycle (0 = unlimited bandwidth: no
    /// contention, only `latency`).
    pub port_bytes: u32,
    /// Bytes of consecutive addresses mapped to one slice before the next.
    pub interleave_bytes: u32,
}

impl Default for XbarConfig {
    fn default() -> Self {
        XbarConfig { latency: 0, port_bytes: 0, interleave_bytes: 256 }
    }
}

impl XbarConfig {
    /// No latency and unlimited bandwidth: the crossbar has no timing effect.
    pub fn is_ideal(&self) -> bool {
        self.latency == 0 && self.port_bytes == 0
    }
}

/// Crossbar counters. Busy figures are bytes moved through each port, so
/// `bytes / (port_bytes x cycles)` is a port's utilization.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct XbarStats {
    /// Request packets (reads, writes, atomics) and response packets.
    pub requests: u64,
    pub responses: u64,
    /// Bytes carried by the request and response networks.
    pub request_bytes: u64,
    pub response_bytes: u64,
    /// Cycles packets waited for a busy port, beyond their unloaded
    /// traversal time.
    pub contention_cycles: u64,
    /// Bytes sent into the request network by each requester and received
    /// from the response network by it.
    pub requester_out_bytes: Vec<u64>,
    pub requester_in_bytes: Vec<u64>,
    /// Bytes received by each slice from the request network and sent back
    /// into the response network.
    pub slice_in_bytes: Vec<u64>,
    pub slice_out_bytes: Vec<u64>,
}

/// One direction of a port.
#[derive(Clone)]
struct Port {
    cal: Option<Calendar>,
}

impl Port {
    fn new(port_bytes: u32) -> Self {
        Port { cal: (port_bytes > 0).then(|| Calendar::new(port_bytes)) }
    }
}

/// See the module documentation.
#[derive(Clone)]
pub struct Crossbar {
    pub cfg: XbarConfig,
    /// Cache node of every slice, in slice order.
    pub slices: Vec<usize>,
    /// Requester port of each cache node (`usize::MAX`: not attached).
    port_of: Vec<usize>,
    req_out: Vec<Port>,
    req_in: Vec<Port>,
    resp_out: Vec<Port>,
    resp_in: Vec<Port>,
    pub stats: XbarStats,
}

const NO_PORT: usize = usize::MAX;

impl Crossbar {
    /// A crossbar in front of the cache nodes `slices`; attach requesters
    /// with [`Crossbar::attach`].
    pub fn new(cfg: XbarConfig, slices: Vec<usize>) -> Self {
        let n = slices.len();
        let ports = |k: usize| (0..k).map(|_| Port::new(cfg.port_bytes)).collect::<Vec<_>>();
        Crossbar {
            cfg,
            req_in: ports(n),
            resp_out: ports(n),
            req_out: Vec::new(),
            resp_in: Vec::new(),
            port_of: Vec::new(),
            stats: XbarStats { slice_in_bytes: vec![0; n], slice_out_bytes: vec![0; n], ..Default::default() },
            slices,
        }
    }

    /// Give cache node `node` a requester port; its misses (and requests
    /// made on its behalf with [`MemSystem::access_from`]) to any slice go
    /// through the crossbar.
    pub fn attach(&mut self, node: usize) {
        if self.port_of.len() <= node {
            self.port_of.resize(node + 1, NO_PORT);
        }
        self.port_of[node] = self.req_out.len();
        self.req_out.push(Port::new(self.cfg.port_bytes));
        self.resp_in.push(Port::new(self.cfg.port_bytes));
        self.stats.requester_out_bytes.push(0);
        self.stats.requester_in_bytes.push(0);
    }

    /// Slice index of an address.
    #[inline]
    pub fn slice_of(&self, addr: Addr) -> usize {
        ((addr / self.cfg.interleave_bytes.max(1) as u64) % self.slices.len() as u64) as usize
    }

    #[inline]
    fn port(&self, node: usize) -> Option<usize> {
        self.port_of.get(node).copied().filter(|&p| p != NO_PORT)
    }

    /// Whether a request from `from` to `to` is routed by this crossbar.
    #[inline]
    fn routes(&self, from: usize, to: usize) -> bool {
        self.port(from).is_some() && self.slices.contains(&to)
    }

    /// Move `bytes` from port `src` to port `dst`, sent at `now`; returns
    /// the arrival cycle.
    fn traverse(&mut self, src: (bool, usize), dst: (bool, usize), bytes: u32, now: Cycle, floor: Cycle) -> Cycle {
        let lat = self.cfg.latency as Cycle;
        let pb = self.cfg.port_bytes;
        if pb == 0 {
            return now + lat;
        }
        let n = bytes.div_ceil(pb).max(1) as Cycle;
        let (s_net, d_net) =
            if src.0 { (&mut self.req_out, &mut self.req_in) } else { (&mut self.resp_out, &mut self.resp_in) };
        let s = s_net[src.1].cal.as_mut().expect("bandwidth-limited port");
        s.set_floor(floor);
        let end_src = s.reserve_amount(now, bytes.max(1));
        let d = d_net[dst.1].cal.as_mut().expect("bandwidth-limited port");
        d.set_floor(floor);
        let start = (end_src.saturating_sub(n) + lat).max(now + lat);
        let arrive = d.reserve_amount(start, bytes.max(1)) - 1;
        self.stats.contention_cycles += arrive - (now + lat + n - 1);
        arrive
    }

    /// A request packet from requester `port` to slice `slice`.
    fn request(&mut self, port: usize, slice: usize, bytes: u32, now: Cycle, floor: Cycle) -> Cycle {
        self.stats.requests += 1;
        self.stats.request_bytes += bytes as u64;
        self.stats.requester_out_bytes[port] += bytes as u64;
        self.stats.slice_in_bytes[slice] += bytes as u64;
        self.traverse((true, port), (true, slice), bytes, now, floor)
    }

    /// A response packet from slice `slice` back to requester `port`.
    fn response(&mut self, slice: usize, port: usize, bytes: u32, now: Cycle, floor: Cycle) -> Cycle {
        self.stats.responses += 1;
        self.stats.response_bytes += bytes as u64;
        self.stats.slice_out_bytes[slice] += bytes as u64;
        self.stats.requester_in_bytes[port] += bytes as u64;
        // Responses are made in the order requests are simulated, so the
        // calendar floor still holds for them.
        self.traverse((false, slice), (false, port), bytes, now, floor)
    }

    /// Forget all bookings (keep the statistics).
    pub fn reset_timing(&mut self) {
        let pb = self.cfg.port_bytes;
        for p in self.req_out.iter_mut().chain(&mut self.req_in).chain(&mut self.resp_out).chain(&mut self.resp_in) {
            *p = Port::new(pb);
        }
    }

    pub fn reset_stats(&mut self) {
        let z = |v: &mut Vec<u64>| v.iter_mut().for_each(|x| *x = 0);
        let s = &mut self.stats;
        (s.requests, s.responses, s.request_bytes, s.response_bytes, s.contention_cycles) = (0, 0, 0, 0, 0);
        z(&mut s.requester_out_bytes);
        z(&mut s.requester_in_bytes);
        z(&mut s.slice_in_bytes);
        z(&mut s.slice_out_bytes);
    }
}

impl MemSystem {
    /// Install a crossbar in front of its slices: every slice's sets are
    /// indexed without the slice-select digits. Requesters are attached
    /// with `self.xbar.as_mut().unwrap().attach(node)`.
    pub fn set_crossbar(&mut self, xbar: Crossbar) {
        let n = xbar.slices.len() as u64;
        for &s in &xbar.slices {
            let c = &mut self.caches[s];
            let il = (xbar.cfg.interleave_bytes as u64 / c.line_bytes() as u64).max(1);
            c.set_slicing(n, il);
        }
        // Requesters attached to slice 0 are above every slice (inclusive
        // slices back-invalidate them).
        let first = xbar.slices[0];
        let reqs: Vec<usize> = self.uppers.get(first).cloned().unwrap_or_default();
        for &s in &xbar.slices[1..] {
            if self.uppers.len() <= s {
                self.uppers.resize(s + 1, Vec::new());
            }
            for &r in &reqs {
                if !self.uppers[s].contains(&r) {
                    self.uppers[s].push(r);
                }
            }
        }
        self.xbar = Some(Box::new(xbar));
    }

    /// The cache that serves a request of `from` to `to` for `addr`: the
    /// owning slice when the crossbar routes it, else `to`.
    pub fn route(&self, from: usize, to: usize, addr: Addr) -> usize {
        let addr = self.phys_addr(addr);
        match self.xbar.as_ref().filter(|x| x.routes(from, to)) {
            Some(x) => x.slices[x.slice_of(addr)],
            None => to,
        }
    }

    /// An access by requester `from` (a cache node with a crossbar port) to
    /// cache `to`. When `to` is a slice of the crossbar, the request goes
    /// to the slice that owns `addr`, through the crossbar both ways (reads
    /// and atomics) or one way (posted writes). Otherwise it is a plain
    /// [`MemSystem::access`] of `to`.
    pub fn access_from(&mut self, from: usize, to: usize, addr: Addr, kind: AccessKind, pc: Addr, now: Cycle) -> Cycle {
        let addr = self.phys_addr(addr);
        let bytes = self.caches[from].cfg.line_bytes.min(self.caches[to].line_bytes());
        self.access_via(from, to, addr, kind, bytes, pc, now, false)
    }

    /// A store of requester `from` into `to` (as [`MemSystem::access_from`])
    /// that writes only the bytes of `mask`: bit `i` stands for byte
    /// `addr + i`. A write-validate cache that allocates the line without a
    /// fetch remembers which bytes are valid, so a later read of the rest
    /// of the line fetches it from the next level.
    pub fn store_from(&mut self, from: usize, to: usize, addr: Addr, mask: u128, pc: Addr, now: Cycle) -> Cycle {
        self.store_bytes = Some((self.phys_addr(addr), mask));
        let t = self.access_from(from, to, addr, AccessKind::Write, pc, now);
        self.store_bytes = None;
        t
    }

    /// An atomic read-modify-write of requester `from` at `to` (as
    /// [`MemSystem::access_from`] with a read, which also brings the line
    /// into `to`). Its request packet carries `CTRL_BYTES` plus the
    /// `operand_bytes` of the operands; its response carries the
    /// `result_bytes` of the old values (at least `CTRL_BYTES`: a result-less
    /// atomic is acknowledged). Returns the cycle the response arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn atomic_from(
        &mut self,
        from: usize,
        to: usize,
        addr: Addr,
        operand_bytes: u32,
        result_bytes: u32,
        pc: Addr,
        now: Cycle,
    ) -> Cycle {
        let addr = self.phys_addr(addr);
        let floor = self.floor();
        let Some(x) = self.xbar.as_mut().filter(|x| x.routes(from, to)) else {
            return self.access_inner(to, addr, AccessKind::Read, pc, now, false, false);
        };
        let port = x.port(from).expect("routed requester has a port");
        let slice = x.slice_of(addr);
        let node = x.slices[slice];
        let arrive = x.request(port, slice, CTRL_BYTES + operand_bytes, now, floor);
        let ready = self.access_inner(node, addr, AccessKind::Read, pc, arrive, false, false);
        let x = self.xbar.as_mut().expect("crossbar");
        x.response(slice, port, result_bytes.max(CTRL_BYTES), ready, floor)
    }

    /// The next-level access of a miss (or a write) of `from` to `to`,
    /// through the crossbar when it routes them; `bytes` is the size of the
    /// data moved.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn access_via(
        &mut self,
        from: usize,
        to: usize,
        addr: Addr,
        kind: AccessKind,
        bytes: u32,
        pc: Addr,
        now: Cycle,
        upper_prefetch: bool,
    ) -> Cycle {
        let floor = self.floor();
        let Some(x) = self.xbar.as_mut().filter(|x| x.routes(from, to)) else {
            return self.access_inner(to, addr, kind, pc, now, false, upper_prefetch);
        };
        let port = x.port(from).expect("routed requester has a port");
        let slice = x.slice_of(addr);
        let node = x.slices[slice];
        let write = kind == AccessKind::Write;
        let req = if write { bytes.max(CTRL_BYTES) } else { CTRL_BYTES };
        let arrive = x.request(port, slice, req, now, floor);
        let ready = self.access_inner(node, addr, kind, pc, arrive, false, upper_prefetch);
        if write || self.pf_dropped {
            return ready;
        }
        let x = self.xbar.as_mut().expect("crossbar");
        x.response(slice, port, bytes, ready, floor)
    }

    /// A posted write-back of a line of `from` into `to`, through the
    /// crossbar when it routes them.
    pub(super) fn writeback_via(&mut self, from: usize, to: usize, addr: Addr, bytes: u32, now: Cycle) {
        let floor = self.floor();
        let Some(x) = self.xbar.as_mut().filter(|x| x.routes(from, to)) else {
            return self.writeback(to, addr, now);
        };
        let port = x.port(from).expect("routed requester has a port");
        let slice = x.slice_of(addr);
        let node = x.slices[slice];
        let arrive = x.request(port, slice, bytes.max(CTRL_BYTES), now, floor);
        self.writeback(node, addr, arrive);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::{CacheConfig, DramConfig, WriteMiss};

    /// Two requesters, `n` slices of a 64 KiB L2 in total.
    fn sys(n: usize, cfg: XbarConfig) -> (MemSystem, Vec<usize>, Vec<usize>) {
        let mut m = MemSystem::new(DramConfig::default());
        let slices: Vec<usize> = (0..n)
            .map(|i| {
                m.add_cache(
                    CacheConfig {
                        name: format!("l2.{i}"),
                        size_kb: 64 / n as u32,
                        assoc: 4,
                        line_bytes: 32,
                        hit_latency: 10,
                        mshrs: 8,
                        ports: 1,
                        write_miss: WriteMiss::Validate,
                        ..Default::default()
                    },
                    None,
                )
            })
            .collect();
        let l1s: Vec<usize> = (0..2)
            .map(|i| {
                m.add_cache(
                    CacheConfig {
                        name: format!("l1.{i}"),
                        size_kb: 1,
                        assoc: 2,
                        line_bytes: 32,
                        hit_latency: 2,
                        write_miss: WriteMiss::NoAllocate,
                        ..Default::default()
                    },
                    Some(slices[0]),
                )
            })
            .collect();
        let mut x = Crossbar::new(cfg, slices.clone());
        for &l in &l1s {
            x.attach(l);
        }
        m.set_crossbar(x);
        (m, slices, l1s)
    }

    #[test]
    fn misses_go_to_the_owning_slice() {
        let (mut m, slices, l1s) = sys(4, XbarConfig { latency: 0, port_bytes: 0, interleave_bytes: 256 });
        for i in 0..4u64 {
            m.access(l1s[0], i * 256 + 32, AccessKind::Read, 0, 0);
        }
        for &s in &slices {
            assert_eq!(m.caches[s].stats.accesses, 1);
        }
        // The same line again from the other requester hits in its slice.
        m.access(l1s[1], 2 * 256 + 32, AccessKind::Read, 0, 10_000);
        assert_eq!(m.caches[slices[2]].stats.hits, 1);
    }

    #[test]
    fn latency_is_added_both_ways() {
        let (mut ideal, _, l1a) = sys(2, XbarConfig::default());
        let (mut slow, _, l1b) = sys(2, XbarConfig { latency: 7, port_bytes: 0, interleave_bytes: 256 });
        let a = ideal.access(l1a[0], 0x1000, AccessKind::Read, 0, 0);
        let b = slow.access(l1b[0], 0x1000, AccessKind::Read, 0, 0);
        assert_eq!(b, a + 14);
        // A hit in the slice: also 2 x latency more.
        let a = ideal.access_from(l1a[0], 0, 0x1000, AccessKind::Read, 0, 50_000);
        let b = slow.access_from(l1b[0], 0, 0x1000, AccessKind::Read, 0, 50_000);
        assert_eq!(b, a + 14);
    }

    #[test]
    fn a_port_serializes_its_bytes() {
        // 8 bytes per cycle: a 32-byte response needs 4 cycles on a port.
        let cfg = XbarConfig { latency: 3, port_bytes: 8, interleave_bytes: 256 };
        let (mut m, slices, l1s) = sys(1, cfg);
        // Warm the line into the slice.
        m.access_from(l1s[0], slices[0], 0x40, AccessKind::Read, 0, 0);
        let t = 100_000;
        let hit = m.caches[slices[0]].cfg.hit_latency as u64;
        // Request: 8 B, one cycle, arrives at t + 3. Response: 4 cycles.
        let one = m.access_from(l1s[0], slices[0], 0x40, AccessKind::Read, 0, t);
        assert_eq!(one, t + 3 + hit + 3 + 3);
        // Two more requests in the same cycle from both requesters to the
        // slice: the slice's one cache port and the response port serialize.
        let a = m.access_from(l1s[0], slices[0], 0x40, AccessKind::Read, 0, t + 1000);
        let b = m.access_from(l1s[1], slices[0], 0x40, AccessKind::Read, 0, t + 1000);
        assert!(b >= a + 4, "{a} {b}");
        assert!(m.xbar.as_ref().unwrap().stats.contention_cycles > 0);
    }

    /// An atomic's request carries its operands and its response the old
    /// values (or an acknowledgement): with 8-byte ports the packet sizes
    /// show in the bytes counted and in the time on the ports.
    #[test]
    fn atomics_carry_their_operands() {
        let cfg = XbarConfig { latency: 3, port_bytes: 8, interleave_bytes: 256 };
        let (mut m, slices, l1s) = sys(1, cfg);
        m.access_from(l1s[0], slices[0], 0x40, AccessKind::Read, 0, 0);
        let x0 = m.xbar.as_ref().unwrap().stats.clone();
        let t = 100_000;
        let hit = m.caches[slices[0]].cfg.hit_latency as u64;
        // 8 lanes, 4-byte operands: request 8 + 32 bytes (5 cycles on each
        // port), response 32 bytes (4 cycles).
        let r = m.atomic_from(l1s[0], slices[0], 0x40, 32, 32, 0, t);
        assert_eq!(r, t + (3 + 4) + hit + (3 + 3));
        let x = m.xbar.as_ref().unwrap().stats.clone();
        assert_eq!(x.request_bytes - x0.request_bytes, 8 + 32);
        assert_eq!(x.response_bytes - x0.response_bytes, 32);
        // Compare-and-swap from one lane: two operands; the 4-byte result
        // travels in one control-word-sized packet.
        m.atomic_from(l1s[0], slices[0], 0x40, 8, 4, 0, t + 1000);
        // Without a result: an acknowledgement.
        m.atomic_from(l1s[0], slices[0], 0x40, 4, 0, 0, t + 2000);
        let y = m.xbar.as_ref().unwrap().stats.clone();
        assert_eq!(y.request_bytes - x.request_bytes, (8 + 8) + (8 + 4));
        assert_eq!(y.response_bytes - x.response_bytes, 8 + 8);
        assert_eq!(y.requests - x0.requests, 3);
        assert_eq!(y.responses - x0.responses, 3);
    }

    #[test]
    fn slices_hold_the_capacity_of_one_cache() {
        // 64 KiB of distinct lines fit in four 16 KiB slices: a second pass
        // over them hits everywhere.
        let (mut m, slices, l1s) = sys(4, XbarConfig::default());
        let lines = 64 * 1024 / 32;
        let mut t = 0;
        for pass in 0..2 {
            for i in 0..lines as u64 {
                t += 40;
                m.access_from(l1s[0], slices[0], i * 32, AccessKind::Read, 0, t);
            }
            if pass == 0 {
                for &s in &slices {
                    m.caches[s].reset_stats();
                }
            }
        }
        let hits: u64 = slices.iter().map(|&s| m.caches[s].stats.hits).sum();
        assert_eq!(hits, lines as u64);
    }
}
