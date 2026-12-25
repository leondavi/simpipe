//! TAGE: a bimodal base table and tagged tables indexed with geometrically
//! longer global histories; the longest matching table provides the
//! prediction (Seznec and Michaud's design, implemented from the published
//! description).

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone, Copy, Default)]
struct TageEntry {
    /// Allocated entries only: an empty entry never matches (tag 0 is a valid tag).
    valid: bool,
    tag: u16,
    ctr: i8, // 3-bit signed: -4..3
    useful: u8,
}

pub(super) const MAX_TAGE_TABLES: usize = 16;

/// Metadata words a TAGE prediction uses: the base-table index and one
/// index per tagged table (the tags use half-word slots `0..MAX_TAGE_TABLES`).
pub(super) const TAGE_META_WORDS: usize = 1 + MAX_TAGE_TABLES;

/// What a TAGE lookup found.
#[derive(Clone, Copy)]
pub(super) struct TageOut {
    pub pred: bool,
    pub provider: Option<usize>,
    pub alt_pred: bool,
    /// The provider's counter is weak (just allocated or undecided).
    pub weak: bool,
    /// Confidence class: 0 = from the base table or a weak provider,
    /// 1 = medium, 2 = saturated provider counter.
    pub conf: u8,
}

#[derive(Clone)]
pub struct Tage {
    base: Vec<u8>,
    tables: Vec<Vec<TageEntry>>,
    table_bits: u32,
    tag_bits: u32,
    base_bits: u32,
    use_alt_on_na: i8,
    tick: u32,
    rng: u32,
    // Incremental folded histories (index and two tag folds per table).
    folds: Vec<[Folded; 3]>,
    saved_folds: Vec<[Folded; 3]>,
    /// Folded histories of other hardware threads (`save_history`).
    slot_folds: Vec<Vec<[Folded; 3]>>,
}

impl Tage {
    pub fn new(cfg: &BpredConfig) -> Self {
        let n = cfg.tage_tables.clamp(1, MAX_TAGE_TABLES as u32) as usize;
        let hist_len = geometric(n, 4.0, cfg.tage_max_history.max(8) as f64);
        let tb = cfg.tage_table_bits;
        let tg = cfg.tage_tag_bits.clamp(4, 16);
        let folds =
            hist_len.iter().map(|&l| [Folded::new(l, tb), Folded::new(l, tg), Folded::new(l, tg - 1)]).collect();
        Tage {
            // Weakly not-taken: unseen branches fall through, as fetch does.
            base: vec![1; 1 << cfg.table_bits],
            tables: vec![vec![TageEntry::default(); 1 << cfg.tage_table_bits]; n],
            table_bits: cfg.tage_table_bits,
            tag_bits: tg,
            base_bits: cfg.table_bits,
            use_alt_on_na: 0,
            tick: 0,
            rng: 0x1234_5678,
            folds,
            saved_folds: Vec::new(),
            slot_folds: Vec::new(),
        }
    }

    #[inline]
    fn index(&self, t: usize, pc: Addr) -> usize {
        let p = pc >> 1;
        ((p ^ (p >> (self.table_bits as u64 - t as u64 % self.table_bits as u64).max(1)) ^ self.folds[t][0].comp)
            as usize)
            & ((1 << self.table_bits) - 1)
    }
    #[inline]
    fn tag(&self, t: usize, pc: Addr) -> u16 {
        let p = pc >> 1;
        ((p ^ self.folds[t][1].comp ^ (self.folds[t][2].comp << 1)) & ((1 << self.tag_bits) - 1)) as u16
    }

    /// Record the indices and tags of `pc` under the current history.
    #[inline]
    fn indices(&self, pc: Addr, x: &mut PredMeta) {
        x.w[0] = pc_index(pc, self.base_bits) as u32;
        for t in 0..self.tables.len() {
            x.w[1 + t] = self.index(t, pc) as u32;
            x.h[t] = self.tag(t, pc);
        }
    }

    pub(super) fn lookup(&self, x: &PredMeta) -> TageOut {
        let base = x.w[0] as usize;
        let base_pred = self.base[base] >= 2;
        let mut provider = None;
        let mut alt = None;
        for t in (0..self.tables.len()).rev() {
            let e = &self.tables[t][x.w[1 + t] as usize];
            if e.valid && e.tag == x.h[t] {
                if provider.is_none() {
                    provider = Some(t);
                } else {
                    alt = Some(t);
                    break;
                }
            }
        }
        let alt_pred = match alt {
            Some(a) => self.tables[a][x.w[1 + a] as usize].ctr >= 0,
            None => base_pred,
        };
        match provider {
            Some(p) => {
                let e = &self.tables[p][x.w[1 + p] as usize];
                let weak = e.ctr == 0 || e.ctr == -1;
                let use_alt = weak && e.useful == 0 && self.use_alt_on_na >= 0;
                let pred = if use_alt { alt_pred } else { e.ctr >= 0 };
                let conf = if use_alt || weak {
                    0
                } else if e.ctr == 3 || e.ctr == -4 {
                    2
                } else {
                    1
                };
                TageOut { pred, provider: Some(p), alt_pred, weak, conf }
            }
            None => {
                let c = self.base[base];
                TageOut { pred: base_pred, provider: None, alt_pred: base_pred, weak: false, conf: (c == 0 || c == 3) as u8 }
            }
        }
    }

    /// Train with the indices the prediction used (the tables may have
    /// changed since, as in hardware that updates at commit). Allocation
    /// happens when TAGE's own prediction was wrong.
    pub(super) fn update(&mut self, x: &PredMeta, taken: bool) {
        let TageOut { pred, provider, alt_pred, weak, .. } = self.lookup(x);
        if let Some(p) = provider {
            let idx = x.w[1 + p] as usize;
            let provider_pred = self.tables[p][idx].ctr >= 0;
            if weak && self.tables[p][idx].useful == 0 && provider_pred != alt_pred {
                let delta = if alt_pred == taken { 1 } else { -1 };
                self.use_alt_on_na = (self.use_alt_on_na + delta).clamp(-8, 7);
            }
            let e = &mut self.tables[p][idx];
            if taken {
                e.ctr = (e.ctr + 1).min(3);
            } else {
                e.ctr = (e.ctr - 1).max(-4);
            }
            if provider_pred != alt_pred {
                if provider_pred == taken {
                    e.useful = (e.useful + 1).min(3);
                } else {
                    e.useful = e.useful.saturating_sub(1);
                }
            }
        } else {
            ctr_update(&mut self.base[x.w[0] as usize], taken, 3);
        }
        // Allocate on misprediction in a longer-history table.
        if pred != taken {
            let start = provider.map(|p| p + 1).unwrap_or(0);
            let mut allocated = false;
            let skip = (xorshift32(&mut self.rng) & 1) as usize;
            for t in (start + skip.min(self.tables.len().saturating_sub(start + 1)))..self.tables.len() {
                let e = &mut self.tables[t][x.w[1 + t] as usize];
                if e.useful == 0 {
                    *e = TageEntry { valid: true, tag: x.h[t], ctr: if taken { 0 } else { -1 }, useful: 0 };
                    allocated = true;
                    break;
                }
            }
            if !allocated {
                for t in start..self.tables.len() {
                    let e = &mut self.tables[t][x.w[1 + t] as usize];
                    e.useful = e.useful.saturating_sub(1);
                }
            }
        }
        // Periodic useful-bit aging.
        self.tick += 1;
        if self.tick >= 256 * 1024 {
            self.tick = 0;
            for t in &mut self.tables {
                for e in t.iter_mut() {
                    e.useful >>= 1;
                }
            }
        }
    }

    pub(super) fn push(&mut self, h: &History) {
        // The three folds of a table share its history length.
        let newb = h.long.get(0);
        for f in self.folds.iter_mut() {
            let oldb = h.long.get(f[0].orig_len());
            f[0].update_bits(newb, oldb);
            f[1].update_bits(newb, oldb);
            f[2].update_bits(newb, oldb);
        }
    }

    pub(super) fn save(&mut self) {
        self.saved_folds.clone_from(&self.folds);
    }

    pub(super) fn load(&mut self) {
        self.folds.clone_from(&self.saved_folds);
    }

    pub(super) fn save_slot(&mut self, slot: usize) {
        slot_save(&mut self.slot_folds, slot, &self.folds);
    }

    pub(super) fn load_slot(&mut self, slot: usize) {
        slot_load(&self.slot_folds, slot, &mut self.folds);
    }

    /// Predict and record the indices in `meta` (words `0..TAGE_META_WORDS`,
    /// half-words `0..MAX_TAGE_TABLES`).
    #[inline]
    pub(super) fn predict_meta(&self, pc: Addr, meta: &mut PredMeta) -> TageOut {
        self.indices(pc, meta);
        self.lookup(meta)
    }

    #[inline]
    pub(super) fn train_meta(&mut self, taken: bool, meta: &PredMeta) {
        self.update(meta, taken);
    }
}

impl DirPredictor for Tage {
    fn predict(&self, _h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        self.predict_meta(pc, meta).pred
    }
    fn train(&mut self, _pc: Addr, taken: bool, meta: &PredMeta) {
        self.train_meta(taken, meta);
    }
    fn update_history(&mut self, h: &History, _pc: Addr, _taken: bool) {
        self.push(h);
    }
    fn checkpoint(&mut self) {
        self.save();
    }
    fn restore(&mut self) {
        self.load();
    }
    fn save_history(&mut self, slot: usize) {
        self.save_slot(slot);
    }
    fn load_history(&mut self, slot: usize) {
        self.load_slot(slot);
    }
}
