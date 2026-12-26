//! TAGE-SC-L: TAGE backed by a loop predictor and a statistical corrector,
//! after Seznec's published design (this is an independent, simplified
//! implementation of its ideas).
//!
//! - The loop predictor learns branches that repeat one direction a fixed
//!   number of times and then flip once (counted loops). Each entry keeps
//!   the trip count, a confidence counter and a speculative iteration
//!   counter advanced at prediction time; once the same trip count has been
//!   seen several times in a row, the loop predictor overrides TAGE, as long
//!   as a global counter says doing so has paid off.
//! - The statistical corrector is a small GEHL-style adder: a bias table
//!   indexed by the PC with TAGE's prediction and confidence, and tables
//!   indexed by the PC and global histories of a few lengths, sum signed
//!   counters. When the sum disagrees with TAGE and its magnitude exceeds an
//!   adaptive threshold, the corrector reverses TAGE's prediction. It fixes
//!   branches that are statistically biased rather than history-correlated,
//!   where TAGE tends to oscillate.

use super::api::*;
use super::tage::{Tage, MAX_TAGE_TABLES, TAGE_META_WORDS};
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

/// Consecutive identical trip counts after which the loop predictor's
/// prediction is used (a 4-bit confidence counter, as random branches
/// repeat a short trip count a few times by chance).
const LOOP_CONF: u8 = 15;
/// Statistical-corrector counters are 6-bit signed.
const SC_MIN: i8 = -32;
const SC_MAX: i8 = 31;
/// Most corrector tables (the bias table included).
pub const MAX_SC_TABLES: usize = 8;

// Metadata words after TAGE's; the corrector's table indices use the
// half-words after TAGE's tags.
const M_FLAGS: usize = TAGE_META_WORDS;
const M_ITER: usize = M_FLAGS + 1;
const M_SUM: usize = M_FLAGS + 2;
const H_SC: usize = MAX_TAGE_TABLES;

// Flag bits in `M_FLAGS` (bits 0..16 hold the loop-table index).
const F_HIT: u32 = 1 << 16;
const F_CONF: u32 = 1 << 17;
const F_LOOP_PRED: u32 = 1 << 18;
const F_TAGE_PRED: u32 = 1 << 19;
const F_SC_USED: u32 = 1 << 20;
const F_SC_PRED: u32 = 1 << 21;

#[derive(Clone, Copy, Default)]
struct LoopEntry {
    valid: bool,
    tag: u16,
    /// Direction of the loop body; the exit goes the other way.
    dir: bool,
    /// Executions per loop instance, the exit included (0 = not learnt).
    trip: u16,
    conf: u8,
    /// Replacement priority: an entry can be replaced once it reaches 0.
    age: u8,
}

#[derive(Clone)]
struct LoopPred {
    entries: Vec<LoopEntry>,
    /// Body iterations seen so far in the current instance, per entry,
    /// advanced at prediction time (speculative).
    spec_iter: Vec<u16>,
    saved_iter: Vec<u16>,
    /// Iteration counts of other hardware threads (`save_history`).
    slot_iter: Vec<Vec<u16>>,
    bits: u32,
}

impl LoopPred {
    fn new(bits: u32) -> Self {
        let n = 1usize << bits;
        LoopPred { entries: vec![LoopEntry::default(); n], spec_iter: vec![0; n], saved_iter: Vec::new(), slot_iter: Vec::new(), bits }
    }
    #[inline]
    fn slot(&self, pc: Addr) -> (usize, u16) {
        (pc_index(pc, self.bits), ((pc >> (self.bits + 1)) & 0xffff) as u16)
    }
    #[inline]
    fn hit(&self, i: usize, tag: u16) -> bool {
        let e = &self.entries[i];
        e.valid && e.tag == tag
    }
}

#[derive(Clone)]
struct Corrector {
    bias: Vec<i8>,
    tables: Vec<Vec<i8>>,
    hist_masks: Vec<u64>,
    bits: u32,
    threshold: i32,
    thr_ctr: i32,
}

impl Corrector {
    fn new(n: usize, bits: u32) -> Self {
        let n = n.clamp(1, MAX_SC_TABLES);
        let lens = if n > 1 { geometric(n - 1, 3.0, 40.0) } else { Vec::new() };
        Corrector {
            bias: vec![0; 1 << bits],
            tables: vec![vec![0; 1 << bits]; n - 1],
            hist_masks: lens.iter().map(|&l| (1u64 << l.min(63)) - 1).collect(),
            bits,
            threshold: 6 * n as i32 + 6,
            thr_ctr: 0,
        }
    }
    #[inline]
    fn bias_index(&self, pc: Addr, tage_pred: bool, conf: u8) -> usize {
        ((pc_index(pc, self.bits - 3) << 3) | ((tage_pred as usize) << 2) | conf as usize) & ((1 << self.bits) - 1)
    }
    #[inline]
    fn index(&self, j: usize, pc: Addr, ghr: u64) -> usize {
        let h = fold(ghr & self.hist_masks[j], self.bits) as usize;
        (pc_index(pc, self.bits) ^ h ^ (j.wrapping_mul(0x9e5) & ((1 << self.bits) - 1))) & ((1 << self.bits) - 1)
    }
}

#[derive(Clone)]
pub struct TageScL {
    tage: Tage,
    lp: LoopPred,
    sc: Corrector,
    /// Whether overriding TAGE with a confident loop prediction pays off.
    use_loop: i8,
}

impl TageScL {
    pub fn new(cfg: &BpredConfig) -> Self {
        TageScL {
            tage: Tage::new(cfg),
            lp: LoopPred::new(cfg.loop_bits.clamp(1, 16)),
            sc: Corrector::new(cfg.sc_tables as usize, cfg.sc_table_bits.clamp(4, 16)),
            use_loop: 0,
        }
    }
}

impl DirPredictor for TageScL {
    fn predict(&self, h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        let t = self.tage.predict_meta(pc, h.path, meta);
        // Statistical corrector.
        let sc = &self.sc;
        let bi = sc.bias_index(pc, t.pred, t.conf);
        meta.h[H_SC] = bi as u16;
        let mut sum = 2 * sc.bias[bi] as i32 + 1;
        for j in 0..sc.tables.len() {
            let i = sc.index(j, pc, h.ghr);
            meta.h[H_SC + 1 + j] = i as u16;
            sum += 2 * sc.tables[j][i] as i32 + 1;
        }
        let sc_pred = sum >= 0;
        let sc_used = sc_pred != t.pred && sum.abs() >= sc.threshold;
        let mut pred = if sc_used { sc_pred } else { t.pred };
        let mut flags = 0u32;
        // Loop predictor.
        let (li, tag) = self.lp.slot(pc);
        flags |= li as u32;
        if self.lp.hit(li, tag) {
            let e = &self.lp.entries[li];
            let iter = self.lp.spec_iter[li];
            let lpred = if e.trip != 0 && iter as u32 + 1 >= e.trip as u32 { !e.dir } else { e.dir };
            flags |= F_HIT | if lpred { F_LOOP_PRED } else { 0 };
            meta.w[M_ITER] = iter as u32;
            // A trip count of 1 or 2 is a branch that flips often, not a loop.
            if e.conf >= LOOP_CONF && e.trip > 2 {
                flags |= F_CONF;
                if self.use_loop >= 0 {
                    pred = lpred;
                }
            }
        }
        if t.pred {
            flags |= F_TAGE_PRED;
        }
        if sc_used {
            flags |= F_SC_USED;
        }
        if sc_pred {
            flags |= F_SC_PRED;
        }
        meta.w[M_FLAGS] = flags;
        meta.w[M_SUM] = sum as u32;
        pred
    }

    fn train(&mut self, pc: Addr, taken: bool, meta: &PredMeta) {
        let flags = meta.w[M_FLAGS];
        let tage_pred = flags & F_TAGE_PRED != 0;
        let sc_pred = flags & F_SC_PRED != 0;
        let main_pred = if flags & F_SC_USED != 0 { sc_pred } else { tage_pred };
        self.tage.train_meta(taken, meta);

        // Statistical corrector.
        let sc = &mut self.sc;
        let sum = meta.w[M_SUM] as i32;
        if sc_pred != tage_pred && sum.abs() >= sc.threshold / 2 {
            // Adapt the threshold to how often reversing TAGE is right.
            sc.thr_ctr += if sc_pred == taken { -1 } else { 1 };
            if sc.thr_ctr >= 32 {
                sc.threshold += 1;
                sc.thr_ctr = 0;
            } else if sc.thr_ctr <= -32 {
                sc.threshold = (sc.threshold - 1).max(2);
                sc.thr_ctr = 0;
            }
        }
        if sc_pred != taken || sum.abs() < sc.threshold {
            sctr_update(&mut sc.bias[meta.h[H_SC] as usize], taken, SC_MIN, SC_MAX);
            for j in 0..sc.tables.len() {
                sctr_update(&mut sc.tables[j][meta.h[H_SC + 1 + j] as usize], taken, SC_MIN, SC_MAX);
            }
        }

        // Loop predictor.
        let li = (flags & 0xffff) as usize;
        let (_, tag) = self.lp.slot(pc);
        let lp = &mut self.lp;
        if flags & F_HIT != 0 && lp.hit(li, tag) {
            let lpred = flags & F_LOOP_PRED != 0;
            if flags & F_CONF != 0 && lpred != main_pred {
                self.use_loop = (self.use_loop + if lpred == taken { 1 } else { -1 }).clamp(-8, 7);
            }
            let e = &mut lp.entries[li];
            let iter = meta.w[M_ITER];
            if taken == e.dir {
                if iter >= u16::MAX as u32 - 1 {
                    // Too long to be a counted loop.
                    e.valid = false;
                } else if e.trip != 0 && iter + 1 >= e.trip as u32 {
                    // Ran past the learnt exit.
                    e.conf = 0;
                }
            } else {
                let seen = iter + 1;
                if seen == 1 {
                    // Two "exits" in a row: the repeated direction is the
                    // other one. Re-learn with the body direction flipped.
                    e.dir = !e.dir;
                    e.trip = 0;
                    e.conf = 0;
                } else if seen == e.trip as u32 {
                    if e.conf < LOOP_CONF {
                        e.conf += 1;
                    } else {
                        e.age = (e.age + 1).min(7);
                    }
                } else {
                    e.trip = seen as u16;
                    e.conf = 0;
                }
            }
        } else if main_pred != taken {
            // A misprediction may be a loop exit: allocate, assuming the
            // body goes the other way.
            let e = &mut lp.entries[li];
            if !e.valid || e.age == 0 {
                *e = LoopEntry { valid: true, tag, dir: !taken, trip: 0, conf: 0, age: 7 };
                lp.spec_iter[li] = 0;
            } else {
                e.age -= 1;
            }
        }
    }

    fn update_history(&mut self, h: &History, pc: Addr, taken: bool) {
        self.tage.push(h);
        let (li, tag) = self.lp.slot(pc);
        if self.lp.hit(li, tag) {
            let it = &mut self.lp.spec_iter[li];
            *it = if taken == self.lp.entries[li].dir { it.saturating_add(1) } else { 0 };
        }
    }

    fn checkpoint(&mut self) {
        self.tage.save();
        self.lp.saved_iter.clone_from(&self.lp.spec_iter);
    }

    fn restore(&mut self) {
        self.tage.load();
        self.lp.spec_iter.clone_from(&self.lp.saved_iter);
    }

    fn save_history(&mut self, slot: usize) {
        self.tage.save_slot(slot);
        slot_save(&mut self.lp.slot_iter, slot, &self.lp.spec_iter);
    }

    fn load_history(&mut self, slot: usize) {
        self.tage.load_slot(slot);
        slot_load(&self.lp.slot_iter, slot, &mut self.lp.spec_iter);
    }
}
