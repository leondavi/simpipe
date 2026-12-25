//! Global-memory effects beyond the coherent model: the write-back of the
//! L2 at the end of a launch, and the relaxed memory model
//! (`memory_model = "relaxed"`).
//!
//! Under the relaxed model a store is *visible* to other CUs only from the
//! cycle the L2 has accepted it (its completion). Until then it waits in a
//! queue, and its own CU sees it through an overlay (a CU's SGs share its
//! L1, which the store writes through). Every CU keeps the data its L1 lines
//! were filled with: a load that hits in the L1 returns that copy, which is
//! stale if another CU's store became visible after the fill. A fence
//! (`membar`) or an acquire load invalidates the CU's L1 (contents and
//! copies), so later loads miss and read the current data from the L2;
//! `ld.global.cg` and `ld.acquire` read at the L2 themselves. Atomics are
//! performed at the L2 after the CU's own pending stores to the same words.
//!
//! The model is deterministic: visibility is ordered by (cycle, issue
//! order) and the engine applies memory instructions in a fixed order.

use super::*;
use crate::mem::guest::FastMap;

/// A store that has not reached the L2: the 4-byte word, the bytes it
/// writes (mask) and their values in place.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    visible_at: u64,
    seq: u64,
    cu: usize,
    word: u64,
    mask: u8,
    value: u32,
}

/// State of the relaxed memory model.
#[derive(Default)]
pub(super) struct Relaxed {
    pub(super) on: bool,
    /// L1 line size (bytes) of the copies.
    line: u64,
    /// All pending stores, by visibility.
    queue: BinaryHeap<Reverse<Pending>>,
    /// Per CU: its pending stores by word, oldest first (its overlay).
    own: Vec<FastMap<u64, Vec<Pending>>>,
    /// Pending stores applied early (before an atomic of their CU); skipped
    /// when they reach the front of the queue.
    early: FastMap<u64, ()>,
    /// Per CU: the data each of its L1 lines was filled with. Copies of
    /// lines the L1 evicted are dropped once there are twice as many copies
    /// as L1 lines (see `trim`).
    copies: Vec<FastMap<u64, Vec<u8>>>,
    /// L1 lines per CU.
    l1_lines: usize,
    seq: u64,
    /// Loaded elements whose value differed from global memory.
    pub(super) stale_loads: u64,
}

impl Relaxed {
    pub(super) fn new(cfg: &GpuConfig) -> Self {
        let n = cfg.num_sms as usize;
        Relaxed {
            on: cfg.memory_model == MemoryModel::Relaxed,
            line: cfg.l1.line_bytes.max(4) as u64,
            l1_lines: (cfg.l1.size_kb as usize * 1024 / cfg.l1.line_bytes.max(4) as usize).max(1),
            own: vec![FastMap::default(); n],
            copies: vec![FastMap::default(); n],
            ..Default::default()
        }
    }

    /// Make the stores that reached the L2 by cycle `t` visible to all CUs.
    pub(super) fn advance(&mut self, gmem: &mut GuestMemory, t: u64) {
        while let Some(&Reverse(p)) = self.queue.peek() {
            if p.visible_at > t {
                break;
            }
            self.queue.pop();
            if self.early.remove(&p.seq).is_none() {
                write_masked(gmem, p.word, p.mask, p.value);
            }
            self.forget(p);
        }
    }

    /// Remove `p` from its CU's overlay.
    fn forget(&mut self, p: Pending) {
        if let Some(v) = self.own[p.cu].get_mut(&p.word) {
            v.retain(|q| q.seq != p.seq);
            if v.is_empty() {
                self.own[p.cu].remove(&p.word);
            }
        }
    }

    /// CU `cu` stores `len` bytes of `value` at `a`; visible to the other
    /// CUs from `visible_at`.
    pub(super) fn store(&mut self, cu: usize, a: u64, len: u64, value: u32, visible_at: u64) {
        let word = a & !3;
        let sh = (a & 3) * 8;
        let mask = (((1u32 << len) - 1) << (a & 3)) as u8;
        self.seq += 1;
        let p = Pending { visible_at, seq: self.seq, cu, word, mask, value: value << sh };
        self.queue.push(Reverse(p));
        self.own[cu].entry(word).or_default().push(p);
        // Write-through: the CU's own L1 copy of the line is updated.
        let line = a / self.line * self.line;
        if let Some(c) = self.copies[cu].get_mut(&line) {
            let off = (a - line) as usize;
            c[off..off + len as usize].copy_from_slice(&value.to_le_bytes()[..len as usize]);
        }
    }

    /// The value CU `cu` loads: `len` bytes at `a`, with the L1 outcome of
    /// its sector (`hit`) and whether the load reads at the L2.
    pub(super) fn load(&mut self, gmem: &mut GuestMemory, cu: usize, a: u64, len: u64, hit: bool, at_l2: bool) -> u32 {
        let line = a / self.line * self.line;
        let copy = if hit && !at_l2 { self.copies[cu].get(&line) } else { None };
        let pend = self.own[cu].get(&(a & !3));
        let mut out = [0u8; 4];
        let mut truth = [0u8; 4];
        for (i, (o, tr)) in out.iter_mut().zip(truth.iter_mut()).enumerate().take(len as usize) {
            let b = a + i as u64;
            *tr = gmem.read_u8(b);
            let bit = 1u8 << (b & 3);
            *o = match pend.and_then(|v| v.iter().rev().find(|p| p.mask & bit != 0)) {
                Some(p) => (p.value >> ((b & 3) * 8)) as u8,
                None => match copy {
                    Some(c) => c[(b - line) as usize],
                    None => *tr,
                },
            };
        }
        if out != truth && pend.is_none() {
            self.stale_loads += 1;
        }
        u32::from_le_bytes(out)
    }

    /// CU `cu`'s L1 filled the line holding `a` from the L2.
    pub(super) fn fill(&mut self, gmem: &mut GuestMemory, cu: usize, a: u64) {
        let line = a / self.line * self.line;
        let mut data = vec![0u8; self.line as usize];
        gmem.read_bytes(line, &mut data);
        // The CU's own stores still in flight are part of what it sees (its
        // L1 is written through), oldest first.
        for w in (line..line + self.line).step_by(4) {
            if let Some(v) = self.own[cu].get(&w) {
                for p in v {
                    for i in 0..4u64 {
                        if p.mask & (1 << i) != 0 {
                            data[(w - line + i) as usize] = (p.value >> (8 * i)) as u8;
                        }
                    }
                }
            }
        }
        self.copies[cu].insert(line, data);
    }

    /// An atomic of CU `cu` at `a` is about to be performed at the L2: its
    /// own pending stores to that word go first, and its L1 copy of the
    /// line is dropped (atomics bypass the L1).
    pub(super) fn before_atomic(&mut self, gmem: &mut GuestMemory, cu: usize, a: u64) {
        if let Some(v) = self.own[cu].remove(&(a & !3)) {
            for p in v {
                write_masked(gmem, p.word, p.mask, p.value);
                self.early.insert(p.seq, ());
            }
        }
        self.copies[cu].remove(&(a / self.line * self.line));
    }

    /// Drop CU `cu`'s copies of the lines its L1 no longer holds
    /// (`resident(line)` false), once they outnumber its L1 lines twice. A
    /// later load of such a line misses and fills it again, which replaces
    /// the copy, so dropping it changes nothing. Called before the CU's
    /// memory instructions of a cycle access the L1.
    pub(super) fn trim(&mut self, cu: usize, resident: impl Fn(u64) -> bool) {
        let c = &mut self.copies[cu];
        if c.len() > 2 * self.l1_lines {
            c.retain(|&line, _| resident(line));
        }
    }

    /// Copies of L1 lines CU `cu` holds.
    #[cfg(test)]
    pub(super) fn copies_held(&self, cu: usize) -> usize {
        self.copies[cu].len()
    }

    /// A fence or acquire on CU `cu`: its L1 copies are invalidated.
    pub(super) fn invalidate(&mut self, cu: usize) {
        self.copies[cu].clear();
    }
}

fn write_masked(gmem: &mut GuestMemory, word: u64, mask: u8, value: u32) {
    for i in 0..4u64 {
        if mask & (1 << i) != 0 {
            gmem.write_u8(word + i, (value >> (8 * i)) as u8);
        }
    }
}

impl Engine<'_> {
    /// End of the launch at cycle `t`: make every pending store visible,
    /// write every dirty line of the last-level cache(s) back to DRAM and
    /// let the DRAM serve all posted writes. The lines stay valid (clean),
    /// so `warm_caches` keeps them.
    ///
    /// The launch's `cycles` end when its last SG retires; the write-back
    /// runs after that and its duration is reported separately as
    /// `l2_flush_cycles`. Its DRAM writes, bytes and bus time are part of
    /// the launch's DRAM statistics, so every byte the kernel stored is
    /// counted once, in the launch that stored it.
    ///
    /// Kernels that run concurrently on streams share the L2: there only
    /// the kernel that ends last writes it back (with every line the
    /// overlapping kernels left dirty). With a DRAM shared with a CPU the
    /// write-backs are queued but not drained, so the CPU's queued writes
    /// are not forced out, and `l2_flush_cycles` is 0.
    pub(super) fn write_back_at_end(&mut self, t: u64) {
        self.mm.advance(self.gmem, u64::MAX);
        if self.flush_at_end {
            self.write_back_l2(t);
        }
    }

    /// Write every dirty line of the last-level cache(s) back at `t`.
    pub(super) fn write_back_l2(&mut self, t: u64) {
        let mut lines = 0;
        for node in 0..self.ms.caches.len() {
            if self.ms.caches[node].next.is_none() {
                lines += self.ms.write_back_dirty(node, t);
            }
        }
        let end = if self.drain_at_end { self.ms.dram.drain_writes(t) } else { t };
        self.stats.l2_flush_lines = lines;
        self.stats.l2_flush_cycles = end - t;
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{preset, Gpu};
    use super::*;

    /// A streaming kernel under the relaxed model: each CU keeps copies of
    /// at most about twice its L1's lines (not of every line it ever
    /// filled), and the results are those of a run with all copies kept
    /// (the dropped ones were of evicted lines, never read again).
    #[test]
    fn relaxed_l1_copies_stay_bounded() {
        let src = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/vector_add.simt"));
        let k = Gpu::assemble(src).unwrap();
        let n = 1u32 << 16;
        let mut cfg = preset("edu-small").unwrap();
        cfg.memory_model = MemoryModel::Relaxed;
        let mut g = Gpu::new(cfg.clone()).unwrap();
        let (a, b, c) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
        let data: Vec<u32> = (0..n).map(|i| (i as f32).to_bits()).collect();
        g.write_u32s(a, &data);
        g.write_u32s(b, &data);
        let params = [a as u32, b as u32, c as u32, n];
        let e = Engine::new(&cfg, &k, &params, [n / 256, 1, 1], [256, 1, 1], &mut g.mem, &g.allocations).unwrap();
        let mut run = e.start();
        let mut most = 0;
        while !run.advance(run.cycle() + 500, false).unwrap() {
            most = (0..cfg.num_sms as usize).map(|cu| run.eng.mm.copies_held(cu)).max().unwrap().max(most);
        }
        let lines = run.eng.mm.l1_lines;
        let filled = 3 * 4 * n as usize / cfg.l1.line_bytes as usize / cfg.num_sms as usize;
        assert!(filled > 4 * lines, "the test must stream through more than the L1s hold");
        assert!(most <= 2 * lines + 64, "{most} copies held for {lines} L1 lines");
        let (st, _) = run.finish().unwrap();
        assert_eq!(st.stale_loads, 0);
        let out = g.read_u32s(c, n as usize);
        assert!(out.iter().enumerate().all(|(i, &v)| f32::from_bits(v) == 2.0 * i as f32));
    }
}
