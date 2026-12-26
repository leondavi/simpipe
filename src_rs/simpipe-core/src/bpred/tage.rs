//! TAGE: a bimodal base table and tagged tables indexed with geometrically
//! longer global histories; the longest matching table provides the
//! prediction (Seznec and Michaud's design, implemented from the published
//! description).
//!
//! As in the published design, tags widen with the history length and the
//! index hashes the path history with the global history. One departure:
//! the global history is compressed by polynomial division (a CRC of the
//! history window, kept incrementally) rather than by XOR-folding it into
//! a circular register. A fold maps outcomes `w` positions apart onto the
//! same bit, so the histories of a loop or a periodic branch at different
//! iterations, which differ by outcomes moved a whole number of periods,
//! often share index and tag in every table; dividing by a primitive
//! polynomial keeps them apart. It costs the same few operations per
//! branch.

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
    /// Tag mask of each table (tags widen with the history length).
    tag_masks: Vec<u16>,
    /// Path-history bits hashed into each table's index.
    path_masks: Vec<u64>,
    base_bits: u32,
    use_alt_on_na: i8,
    tick: u32,
    rng: u32,
    /// History length of each table.
    hist_len: Vec<usize>,
    /// Compressed histories per table: for the index (`table_bits` wide)
    /// and for the tag (the table's tag width).
    folds: Vec<[PolyFold; 2]>,
    saved_folds: Vec<[PolyFold; 2]>,
    /// Compressed histories of other hardware threads (`save_history`).
    slot_folds: Vec<Vec<[PolyFold; 2]>>,
}

/// Primitive polynomials over GF(2) of degree 1 to 24, the `x^degree` term
/// included.
const PRIMITIVE: [u64; 25] = [
    0, 0x3, 0x7, 0xB, 0x13, 0x25, 0x43, 0x89, 0x11D, 0x211, 0x409, 0x805, 0x1053, 0x201B, 0x4443, 0x8003, 0x1100B,
    0x20009, 0x40081, 0x80027, 0x100009, 0x200005, 0x400003, 0x800021, 0x1000087,
];

/// The newest `len` history bits as the remainder of their polynomial
/// (newest bit at `x^0`) divided by a primitive polynomial of degree `w`,
/// updated in constant time per branch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PolyFold {
    comp: u64,
    poly: u64,
    /// `x^len` modulo the polynomial: the bit leaving the window.
    out: u64,
    w: u32,
}

impl PolyFold {
    fn new(len: usize, w: u32) -> Self {
        let w = w.clamp(1, 24);
        let poly = PRIMITIVE[w as usize];
        let mut out = 1u64;
        for _ in 0..len {
            out <<= 1;
            if out >> w != 0 {
                out ^= poly;
            }
        }
        PolyFold { comp: 0, poly, out, w }
    }
    /// Shift in the newest bit `newb`; `oldb` is the bit `len` pushes ago.
    #[inline]
    fn update(&mut self, newb: u64, oldb: u64) {
        let c = (self.comp << 1) | newb;
        let c = c ^ (self.poly & 0u64.wrapping_sub(c >> self.w));
        self.comp = c ^ (self.out & 0u64.wrapping_sub(oldb));
    }
}

/// Tag width of each of the `n` tagged tables: from `tage_tag_bits -
/// tage_tag_spread` for the shortest history to `tage_tag_bits +
/// tage_tag_spread` for the longest, growing linearly, each within 4..=16.
/// Longer histories see more distinct contexts, so they get wider tags (as
/// in the published design); the mean stays `tage_tag_bits`.
pub fn tag_widths(cfg: &BpredConfig) -> Vec<u32> {
    let n = cfg.tage_tables.clamp(1, MAX_TAGE_TABLES as u32) as i64;
    let (mid, spread) = (cfg.tage_tag_bits as i64, cfg.tage_tag_spread as i64);
    (0..n)
        .map(|t| {
            let w = if n == 1 { mid } else { mid - spread + (2 * spread * t * 2 + (n - 1)) / (2 * (n - 1)) };
            w.clamp(4, 16) as u32
        })
        .collect()
}

/// Storage of a TAGE predictor in bits: the 2-bit base table, and per
/// tagged entry its tag, a 3-bit counter and a 2-bit useful counter.
pub fn storage_bits(cfg: &BpredConfig) -> u64 {
    let entries = 1u64 << cfg.tage_table_bits.min(30);
    let base = (1u64 << cfg.table_bits.min(30)) * 2;
    base + tag_widths(cfg).iter().map(|&w| entries * (w as u64 + 5)).sum::<u64>()
}

/// Rotate the low `bits` bits of `x` left by `r` (`r < bits`).
#[inline]
fn rotl(x: u64, r: u32, bits: u32) -> u64 {
    let m = (1u64 << bits) - 1;
    if r == 0 {
        x & m
    } else {
        ((x << r) | ((x & m) >> (bits - r))) & m
    }
}

impl Tage {
    pub fn new(cfg: &BpredConfig) -> Self {
        let n = cfg.tage_tables.clamp(1, MAX_TAGE_TABLES as u32) as usize;
        let hist_len = geometric(n, 4.0, cfg.tage_max_history.max(8) as f64);
        let tb = cfg.tage_table_bits;
        let widths = tag_widths(cfg);
        let folds = hist_len.iter().zip(&widths).map(|(&l, &w)| [PolyFold::new(l, tb), PolyFold::new(l, w)]).collect();
        Tage {
            // Weakly not-taken: unseen branches fall through, as fetch does.
            base: vec![1; 1 << cfg.table_bits],
            tables: vec![vec![TageEntry::default(); 1 << cfg.tage_table_bits]; n],
            table_bits: cfg.tage_table_bits,
            tag_masks: widths.iter().map(|&w| ((1u32 << w) - 1) as u16).collect(),
            // As many path bits as the table has history bits, up to the
            // 16 the branch unit keeps.
            path_masks: hist_len.iter().map(|&l| (1u64 << l.min(16)) - 1).collect(),
            hist_len,
            base_bits: cfg.table_bits,
            use_alt_on_na: 0,
            tick: 0,
            rng: 0x1234_5678,
            folds,
            saved_folds: Vec::new(),
            slot_folds: Vec::new(),
        }
    }

    /// Index of `pc` in table `t`: the PC, the compressed global history
    /// and the path history, each table mixing them differently.
    #[inline]
    fn index(&self, t: usize, pc: Addr, path: u64) -> usize {
        let tb = self.table_bits;
        let p = pc >> 1;
        let shift = (tb as i64 - t as i64).unsigned_abs() as u32 + 1;
        let ph = rotl(fold(path & self.path_masks[t], tb), t as u32 % tb, tb);
        ((p ^ (p >> shift.min(63)) ^ self.folds[t][0].comp ^ ph) as usize) & ((1 << tb) - 1)
    }
    #[inline]
    fn tag(&self, t: usize, pc: Addr) -> u16 {
        let p = pc >> 1;
        ((p ^ self.folds[t][1].comp) as u16) & self.tag_masks[t]
    }

    /// Record the indices and tags of `pc` under the current history.
    #[inline]
    fn indices(&self, pc: Addr, path: u64, x: &mut PredMeta) {
        x.w[0] = pc_index(pc, self.base_bits) as u32;
        for t in 0..self.tables.len() {
            x.w[1 + t] = self.index(t, pc, path) as u32;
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
    /// happens when TAGE's own prediction was wrong, unless the provider
    /// was a newly allocated entry that was right (the alternate prediction
    /// was used and missed: the provider needs time, not company).
    pub(super) fn update(&mut self, x: &PredMeta, taken: bool) {
        let TageOut { pred, provider, alt_pred, weak, .. } = self.lookup(x);
        let mut alloc = pred != taken;
        if let Some(p) = provider {
            let idx = x.w[1 + p] as usize;
            let provider_pred = self.tables[p][idx].ctr >= 0;
            if weak && self.tables[p][idx].useful == 0 {
                if provider_pred == taken {
                    alloc = false;
                }
                if provider_pred != alt_pred {
                    let delta = if alt_pred == taken { 1 } else { -1 };
                    self.use_alt_on_na = (self.use_alt_on_na + delta).clamp(-8, 7);
                }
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
        // Allocate on misprediction in a longer-history table: the first
        // one with a free (not useful) entry or, when there are two, the
        // longer one a third of the time (spreading a branch's entries over
        // the tables). If none is free, the candidates age instead.
        if alloc {
            let start = provider.map(|p| p + 1).unwrap_or(0);
            let mut free = (start..self.tables.len()).filter(|&t| self.tables[t][x.w[1 + t] as usize].useful == 0);
            match (free.next(), free.next()) {
                (Some(a), b) => {
                    let t = match b {
                        Some(b) if xorshift32(&mut self.rng).is_multiple_of(3) => b,
                        _ => a,
                    };
                    self.tables[t][x.w[1 + t] as usize] =
                        TageEntry { valid: true, tag: x.h[t], ctr: if taken { 0 } else { -1 }, useful: 0 };
                }
                (None, _) => {
                    for t in start..self.tables.len() {
                        let e = &mut self.tables[t][x.w[1 + t] as usize];
                        e.useful = e.useful.saturating_sub(1);
                    }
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
        let newb = h.long.get(0);
        for (f, &l) in self.folds.iter_mut().zip(&self.hist_len) {
            let oldb = h.long.get(l);
            f[0].update(newb, oldb);
            f[1].update(newb, oldb);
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
    pub(super) fn predict_meta(&self, pc: Addr, path: u64, meta: &mut PredMeta) -> TageOut {
        self.indices(pc, path, meta);
        self.lookup(meta)
    }

    #[inline]
    pub(super) fn train_meta(&mut self, taken: bool, meta: &PredMeta) {
        self.update(meta, taken);
    }
}

impl DirPredictor for Tage {
    fn predict(&self, h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        self.predict_meta(pc, h.path, meta).pred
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpred::{BranchUnit, DirKind, Outcome};
    use crate::types::BranchKind;
    use std::collections::VecDeque;

    /// Mispredictions per period over the second half of a run of `shape`
    /// with period `p`, trained at commit with `depth` branches in flight.
    /// Shape 0: a counted inner loop of `p` iterations inside an outer loop.
    /// Shape 1: a forward branch not taken once every `p` loop iterations.
    fn per_period(cfg: &BpredConfig, shape: u32, p: usize, depth: usize) -> f64 {
        let mut b = BranchUnit::new(cfg.clone());
        let periods = (240_000 / p).max(400);
        let mut inflight = VecDeque::new();
        let mut wrong = 0u64;
        for o in 0..periods {
            for k in 0..p {
                let br: [(u64, bool, u64); 2] = if shape == 0 {
                    [(0x1010, k + 1 != p, 0x100c), (0x1018, true, 0x1008)]
                } else {
                    [(0x1010, k != 0, 0x1018), (0x1020, true, 0x1000)]
                };
                for (j, &(pc, taken, target)) in br.iter().enumerate() {
                    if shape == 0 && j == 1 && k + 1 != p {
                        continue;
                    }
                    let pr = b.predict(0, pc, pc + 4, &BranchInfo { kind: BranchKind::Cond, taken, target });
                    if o >= periods / 2 && pr.outcome == Outcome::Mispredict {
                        wrong += 1;
                    }
                    inflight.push_back(pc);
                    if inflight.len() > depth {
                        b.commit(0, inflight.pop_front().unwrap());
                    }
                }
            }
        }
        wrong as f64 / (periods - periods / 2) as f64
    }

    /// Every inner-loop trip count and every period up to 128 is learnt
    /// after warm-up (fewer than one misprediction in 20 periods), by TAGE
    /// and by TAGE-SC-L's TAGE. With one tag width for every table and no
    /// path history, histories that differ by moving an outcome 90
    /// positions collided in every table at once, and trip counts such as
    /// 44, 49 and 77 or periods such as 25, 30, 40 and 95 mispredicted once
    /// per period for ever.
    #[test]
    fn learns_every_trip_count_and_period() {
        let mut bad = Vec::new();
        for kind in [DirKind::Tage, DirKind::TageScL] {
            let cfg = BpredConfig { kind, ..Default::default() };
            for shape in 0..2 {
                for p in 2..=128 {
                    let r = per_period(&cfg, shape, p, 24);
                    if r >= 0.05 {
                        bad.push((kind, shape, p, r));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "(predictor, shape, period, mispredictions per period): {bad:?}");
    }

    fn meta_of(t: &Tage, pc: u64, path: u64) -> (PredMeta, TageOut) {
        let mut m = PredMeta::default();
        let o = t.predict_meta(pc, path, &mut m);
        (m, o)
    }

    /// The incrementally kept remainder equals the remainder of the whole
    /// window computed directly.
    #[test]
    fn polynomial_folds_match_a_direct_division() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for (len, w) in [(4usize, 7u32), (53, 10), (200, 13), (640, 11), (5, 1), (30, 24)] {
            let mut f = PolyFold::new(len, w);
            let mut h = GHist::new(len + 64);
            let mut bits: Vec<u64> = Vec::new();
            for _ in 0..3 * len + 50 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let b = x & 1;
                h.push(b == 1);
                bits.insert(0, b);
                f.update(h.get(0), h.get(len));
                // Direct: sum of x^a for the set bits of the newest `len`.
                let mut want = 0u64;
                for (a, &bit) in bits.iter().take(len).enumerate() {
                    if bit == 1 {
                        want ^= PolyFold::new(a, w).out;
                    }
                }
                assert_eq!(f.comp, want, "len {len} w {w}");
                assert!(f.comp >> f.w == 0);
            }
        }
    }

    #[test]
    fn tag_widths_grow_with_history_and_keep_the_budget() {
        let cfg = BpredConfig::default();
        assert_eq!(tag_widths(&cfg), vec![7, 8, 9, 10, 11, 12, 13]);
        // 8K x 2 bits of base table and 7 x 1K tagged entries of 3 + 2 bits
        // plus their tags: 15.1 KiB, as with seven 10-bit tags.
        assert_eq!(storage_bits(&cfg), 8192 * 2 + 1024 * (7 * 5 + 70));
        let flat = BpredConfig { tage_tag_spread: 0, ..cfg.clone() };
        assert_eq!(tag_widths(&flat), vec![10; 7]);
        assert_eq!(storage_bits(&flat), storage_bits(&cfg));
        let one = BpredConfig { tage_tables: 1, ..cfg.clone() };
        assert_eq!(tag_widths(&one), vec![10]);
        let wide = BpredConfig { tage_tag_bits: 15, tage_tables: 3, ..cfg };
        assert_eq!(tag_widths(&wide), vec![12, 15, 16]);
    }

    #[test]
    fn allocation_follows_the_published_rules() {
        let cfg = BpredConfig::default();
        let mut t = Tage::new(&cfg);
        let valid = |t: &Tage| t.tables.iter().map(|tb| tb.iter().filter(|e| e.valid).count()).sum::<usize>();
        // The base table predicts not taken: a taken outcome allocates one
        // entry, weak in the outcome's direction.
        let (m, o) = meta_of(&t, 0x4000, 0);
        assert!(o.provider.is_none() && !o.pred);
        t.update(&m, true);
        assert_eq!(valid(&t), 1);
        let (m, o) = meta_of(&t, 0x4000, 0);
        let p = o.provider.expect("allocated entry provides");
        assert!(o.weak);
        assert_eq!(t.tables[p][m.w[1 + p] as usize].ctr, 0);
        // A weak, new provider that is right while the alternate prediction
        // (the base table, made strongly not taken) is used and wrong does
        // not allocate more entries.
        t.base[m.w[0] as usize] = 0;
        t.use_alt_on_na = 0;
        let (m, o) = meta_of(&t, 0x4000, 0);
        assert!(o.weak && !o.pred && o.alt_pred == o.pred);
        t.update(&m, true);
        assert_eq!(valid(&t), 1, "provider was right: no allocation");
        // The provider mispredicts (now strongly taken): a longer table
        // gets an entry.
        let (m, _) = meta_of(&t, 0x4000, 0);
        t.update(&m, true);
        let (m, o) = meta_of(&t, 0x4000, 0);
        assert!(o.pred && o.provider == Some(p));
        t.update(&m, false);
        assert_eq!(valid(&t), 2);
        let (_, o) = meta_of(&t, 0x4000, 0);
        assert!(o.provider.unwrap() > p, "allocated above the provider");
        // With every candidate useful nothing is allocated, and the
        // candidates' useful counters age instead.
        let mut t = Tage::new(&cfg);
        let (m, _) = meta_of(&t, 0x5000, 0);
        for k in 0..t.tables.len() {
            let i = m.w[1 + k] as usize;
            t.tables[k][i] = TageEntry { valid: true, tag: m.h[k] ^ 1, ctr: 0, useful: 2 };
        }
        t.update(&m, true);
        for k in 0..t.tables.len() {
            let e = t.tables[k][m.w[1 + k] as usize];
            assert_eq!((e.tag, e.useful), (m.h[k] ^ 1, 1), "table {k}");
        }
        // (The base table learns each outcome: alternate them so that each
        // one is mispredicted.)
        t.update(&m, false);
        t.update(&m, true);
        let (_, o) = meta_of(&t, 0x5000, 0);
        assert!(o.provider.is_some(), "allocated once the useful counters reached 0");
        // The periodic reset halves every useful counter.
        let mut t = Tage::new(&cfg);
        t.tables[3][7].useful = 3;
        t.tick = 256 * 1024 - 1;
        let (m, _) = meta_of(&t, 0x6000, 0);
        t.update(&m, false);
        assert_eq!(t.tables[3][7].useful, 1);
    }

    /// Path history separates branches whose global histories are equal.
    #[test]
    fn the_path_history_is_in_the_index() {
        let t = Tage::new(&BpredConfig::default());
        let (a, _) = meta_of(&t, 0x7000, 0x1234);
        let (b, _) = meta_of(&t, 0x7000, 0x4321);
        assert_eq!(a.h, b.h, "tags use the global history only");
        assert_ne!(a.w[1..8], b.w[1..8]);
        // The shortest table uses 4 path bits.
        let (c, _) = meta_of(&t, 0x7000, 0x1234 ^ 0x10);
        assert_eq!(a.w[1], c.w[1]);
    }
}

