//! ITTAGE-style indirect-target predictor, after Seznec's published
//! design, in an independent implementation.
//!
//! A PC-indexed base table of targets is backed by tagged tables indexed
//! with geometrically longer histories. The history mixes the directions
//! of conditional branches (one bit each) with a few bits of every
//! indirect branch target, so the context that selects an interpreter's
//! next handler, or a virtual call's receiver, is visible far back. The
//! longest matching table provides the target; entries carry a confidence
//! counter (a target is replaced only once its confidence is spent) and a
//! usefulness counter that protects them from replacement. Mispredictions
//! allocate an entry in a longer table.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchKind};

pub const MAX_TABLES: usize = 16;
/// History bits pushed per indirect-branch target.
const TARGET_BITS: u32 = 4;

#[derive(Clone, Copy, Default)]
struct Entry {
    valid: bool,
    tag: u16,
    target: Addr,
    /// Confidence in the target, 0..=3.
    ctr: u8,
    useful: u8,
}

// Metadata layout (tags in half-words `0..MAX_TABLES`).
const M_BASE: usize = 0;
const M_IDX: usize = 1;

#[derive(Clone)]
pub struct Ittage {
    base: Vec<(Addr, Addr)>,
    base_bits: u32,
    tables: Vec<Vec<Entry>>,
    table_bits: u32,
    tag_bits: u32,
    hist: GHist,
    folds: Vec<[Folded; 3]>,
    saved_hist: GHist,
    saved_folds: Vec<[Folded; 3]>,
    /// Histories of other hardware threads (`save_history`).
    slots: Vec<(GHist, Vec<[Folded; 3]>)>,
    rng: u32,
    tick: u32,
}

impl Ittage {
    pub fn new(cfg: &BpredConfig) -> Self {
        let n = (cfg.ittage_tables as usize).clamp(1, MAX_TABLES);
        let tb = cfg.ittage_table_bits.clamp(4, 20);
        let tg = cfg.ittage_tag_bits.clamp(4, 16);
        let max_h = cfg.ittage_max_history.clamp(8, 4096) as usize;
        let lens = geometric(n, 4.0, max_h as f64);
        let hist = GHist::new(max_h + 64);
        Ittage {
            base: vec![(Addr::MAX, 0); 1 << cfg.indirect_bits.clamp(2, 20)],
            base_bits: cfg.indirect_bits.clamp(2, 20),
            tables: vec![vec![Entry::default(); 1 << tb]; n],
            table_bits: tb,
            tag_bits: tg,
            saved_hist: hist.clone(),
            hist,
            folds: lens.iter().map(|&l| [Folded::new(l, tb), Folded::new(l, tg), Folded::new(l, tg - 1)]).collect(),
            saved_folds: Vec::new(),
            slots: Vec::new(),
            rng: 0x2468_ace1,
            tick: 0,
        }
    }

    #[inline]
    fn index(&self, t: usize, pc: Addr) -> u32 {
        let p = pc >> 1;
        let sh = (self.table_bits as u64 - t as u64 % self.table_bits as u64).max(1);
        ((p ^ (p >> sh) ^ self.folds[t][0].comp) & ((1 << self.table_bits) - 1)) as u32
    }
    #[inline]
    fn tag(&self, t: usize, pc: Addr) -> u16 {
        let p = (pc >> 1).wrapping_mul(0x9E37_79B9) >> 7;
        ((p ^ self.folds[t][1].comp ^ (self.folds[t][2].comp << 1)) & ((1 << self.tag_bits) - 1)) as u16
    }

    /// Provider and alternate tables matching the indices in `m`.
    fn matches(&self, m: &PredMeta) -> (Option<usize>, Option<usize>) {
        let (mut prov, mut alt) = (None, None);
        for t in (0..self.tables.len()).rev() {
            let e = &self.tables[t][m.w[M_IDX + t] as usize];
            if e.valid && e.tag == m.h[t] {
                if prov.is_none() {
                    prov = Some(t);
                } else {
                    alt = Some(t);
                    break;
                }
            }
        }
        (prov, alt)
    }

    fn base_pred(&self, pc: Addr, m: &PredMeta) -> Option<Addr> {
        let e = self.base[m.w[M_BASE] as usize];
        (e.0 == pc).then_some(e.1)
    }

    /// (final prediction, provider's own target, alternate prediction).
    fn lookup(&self, pc: Addr, m: &PredMeta) -> (Option<Addr>, Option<usize>, Option<Addr>) {
        let (prov, alt) = self.matches(m);
        let alt_pred = match alt {
            Some(a) => Some(self.tables[a][m.w[M_IDX + a] as usize].target),
            None => self.base_pred(pc, m),
        };
        match prov {
            Some(p) => {
                let e = &self.tables[p][m.w[M_IDX + p] as usize];
                // A freshly allocated, unconfirmed entry defers to the alternate.
                let pred = if e.ctr == 0 && alt_pred.is_some() { alt_pred } else { Some(e.target) };
                (pred, prov, alt_pred)
            }
            None => (alt_pred, None, alt_pred),
        }
    }

    fn push_bit(&mut self, b: bool) {
        self.hist.push(b);
        // The three folds of a table share its history length.
        let newb = self.hist.get(0);
        for f in self.folds.iter_mut() {
            let oldb = self.hist.get(f[0].orig_len());
            f[0].update_bits(newb, oldb);
            f[1].update_bits(newb, oldb);
            f[2].update_bits(newb, oldb);
        }
    }
}

impl IndirectPredictor for Ittage {
    fn predict(&self, _h: &History, pc: Addr, m: &mut PredMeta) -> Option<Addr> {
        m.w[M_BASE] = pc_index(pc, self.base_bits) as u32;
        for t in 0..self.tables.len() {
            m.w[M_IDX + t] = self.index(t, pc);
            m.h[t] = self.tag(t, pc);
        }
        self.lookup(pc, m).0
    }

    fn train(&mut self, pc: Addr, target: Addr, m: &PredMeta) {
        let (pred, prov, alt_pred) = self.lookup(pc, m);
        if let Some(p) = prov {
            let e = &mut self.tables[p][m.w[M_IDX + p] as usize];
            let prov_target = e.target;
            if prov_target == target {
                e.ctr = (e.ctr + 1).min(3);
            } else if e.ctr > 0 {
                e.ctr -= 1;
            } else {
                e.target = target;
            }
            if alt_pred != Some(prov_target) {
                if prov_target == target {
                    e.useful = (e.useful + 1).min(3);
                } else {
                    e.useful = e.useful.saturating_sub(1);
                }
            }
        }
        if prov.is_none() || self.base_pred(pc, m) != Some(target) {
            self.base[m.w[M_BASE] as usize] = (pc, target);
        }
        if pred != Some(target) {
            let start = prov.map(|p| p + 1).unwrap_or(0);
            let n = self.tables.len();
            let skip = (xorshift32(&mut self.rng) & 1) as usize;
            let mut allocated = false;
            for t in (start + skip.min(n.saturating_sub(start + 1)))..n {
                let e = &mut self.tables[t][m.w[M_IDX + t] as usize];
                if e.useful == 0 {
                    *e = Entry { valid: true, tag: m.h[t], target, ctr: 0, useful: 0 };
                    allocated = true;
                    break;
                }
            }
            if !allocated {
                for t in start..n {
                    let e = &mut self.tables[t][m.w[M_IDX + t] as usize];
                    e.useful = e.useful.saturating_sub(1);
                }
            }
        }
        self.tick += 1;
        if self.tick >= 128 * 1024 {
            self.tick = 0;
            for t in &mut self.tables {
                for e in t.iter_mut() {
                    e.useful >>= 1;
                }
            }
        }
    }

    fn update_history(&mut self, _h: &History, _pc: Addr, kind: BranchKind, taken: bool, next: Addr) {
        match kind {
            BranchKind::Cond => self.push_bit(taken),
            BranchKind::Indirect | BranchKind::IndirectCall | BranchKind::Return | BranchKind::ReturnCall => {
                let t = (next >> 2) ^ (next >> 7) ^ (next >> 13);
                for k in 0..TARGET_BITS {
                    self.push_bit((t >> k) & 1 != 0);
                }
            }
            BranchKind::Direct | BranchKind::Call => {}
        }
    }

    fn checkpoint(&mut self) {
        self.saved_hist.clone_from(&self.hist);
        self.saved_folds.clone_from(&self.folds);
    }

    fn restore(&mut self) {
        self.hist.clone_from(&self.saved_hist);
        self.folds.clone_from(&self.saved_folds);
    }

    fn save_history(&mut self, slot: usize) {
        if self.slots.len() <= slot {
            self.slots.resize(slot + 1, (self.hist.clone(), self.folds.clone()));
        }
        let s = &mut self.slots[slot];
        s.0.clone_from(&self.hist);
        s.1.clone_from(&self.folds);
    }

    fn load_history(&mut self, slot: usize) {
        if let Some(s) = self.slots.get(slot) {
            self.hist.clone_from(&s.0);
            self.folds.clone_from(&s.1);
        }
    }
}
