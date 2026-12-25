//! Hashed perceptron predictor, after the published perceptron family
//! (Jimenez and Lin; Tarjan and Skadron's hashed variant), in an independent
//! implementation.
//!
//! A third of the tables are indexed by the PC hashed with the newest
//! global history bits, over geometrically increasing lengths (2 to 64
//! bits), which captures pattern correlations as GEHL does. The others cut
//! the global history into equal segments: each segment, hashed with the
//! PC, indexes its own table. A bias table is indexed by the PC alone. The prediction is the sign of the sum of the
//! selected weights. Training adds the outcome (+1 / -1) to every selected
//! weight when the prediction was wrong or the sum was below a threshold,
//! which adapts to keep wrong and low-confidence updates in balance.
//!
//! Because each weight sees only its segment, a branch that depends on one
//! or a few distant history bits (a linearly separable function of them)
//! is learnt even when unrelated branches sit in between, which defeats
//! predictors indexed by a hash of the whole recent history.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

/// Most history tables (the bias table not counted).
pub const MAX_TABLES: usize = 32;
/// Longest history in bits.
pub const MAX_HISTORY: usize = 256;
const WEIGHT_MIN: i8 = -64;
const WEIGHT_MAX: i8 = 63;
const HIST_WORDS: usize = MAX_HISTORY / 64;

#[derive(Clone)]
pub struct Perceptron {
    bias: Vec<i8>,
    tables: Vec<Vec<i8>>,
    bits: u32,
    /// Tables indexed with the newest bits: history masks.
    recent: Vec<u64>,
    /// Bits per history segment (the other tables).
    seg: u32,
    /// Newest history bits (bit 0 of word 0 = newest outcome).
    hist: [u64; HIST_WORDS],
    saved: [u64; HIST_WORDS],
    /// Histories of other hardware threads (`save_history`).
    slots: Vec<[u64; HIST_WORDS]>,
    theta: i32,
    tc: i32,
}

impl Perceptron {
    pub fn new(cfg: &BpredConfig) -> Self {
        let n = (cfg.perceptron_tables as usize).clamp(1, MAX_TABLES);
        let bits = cfg.perceptron_table_bits.clamp(4, 16);
        let n_recent = n / 3;
        let n_seg = n - n_recent;
        let len = (cfg.perceptron_history as usize).clamp(n, MAX_HISTORY);
        let seg = len.div_ceil(n_seg).min(32) as u32;
        let recent = geometric(n_recent, 2.0, len.min(64) as f64).iter().map(|&l| u64::MAX >> (64 - l.clamp(1, 64))).collect();
        Perceptron {
            bias: vec![0; 1 << bits],
            tables: vec![vec![0; 1 << bits]; n],
            bits,
            recent,
            seg,
            hist: [0; HIST_WORDS],
            saved: [0; HIST_WORDS],
            slots: Vec::new(),
            // The classic threshold for n + 1 weights, then adapted.
            theta: (1.93 * (n + 1) as f64 + 14.0) as i32,
            tc: 0,
        }
    }

    /// `w` history bits starting at age `start` (w <= 32).
    #[inline]
    fn segment(&self, start: usize, w: u32) -> u64 {
        let (word, off) = (start / 64, start % 64);
        if word >= HIST_WORDS {
            return 0;
        }
        let mut v = self.hist[word] >> off;
        if off + w as usize > 64 && word + 1 < HIST_WORDS {
            v |= self.hist[word + 1] << (64 - off);
        }
        v & ((1u64 << w) - 1)
    }

    #[inline]
    fn index(&self, j: usize, pc: Addr) -> usize {
        let s = match self.recent.get(j) {
            Some(&mask) => self.hist[0] & mask,
            None => self.segment((j - self.recent.len()) * self.seg as usize, self.seg),
        };
        let x = ((pc >> 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (s.wrapping_add(1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
            ^ ((j as u64 + 1).wrapping_mul(0x1656_67B1_9E37_79F9));
        (x >> (64 - self.bits)) as usize
    }
}

impl DirPredictor for Perceptron {
    fn predict(&self, _h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        let b = pc_index(pc, self.bits);
        meta.w[0] = b as u32;
        // Table indices (at most 16 bits) in the half-words.
        let mut sum = self.bias[b] as i32;
        for (j, t) in self.tables.iter().enumerate() {
            let i = self.index(j, pc);
            meta.h[j] = i as u16;
            sum += t[i] as i32;
        }
        meta.w[1] = sum as u32;
        sum >= 0
    }

    fn train(&mut self, _pc: Addr, taken: bool, meta: &PredMeta) {
        let sum = meta.w[1] as i32;
        let wrong = (sum >= 0) != taken;
        if wrong {
            self.tc += 1;
            if self.tc >= 63 {
                self.theta += 1;
                self.tc = 0;
            }
        } else if sum.abs() <= self.theta {
            self.tc -= 1;
            if self.tc <= -64 {
                self.theta = (self.theta - 1).max(1);
                self.tc = 0;
            }
        }
        if wrong || sum.abs() <= self.theta {
            sctr_update(&mut self.bias[meta.w[0] as usize], taken, WEIGHT_MIN, WEIGHT_MAX);
            for (j, t) in self.tables.iter_mut().enumerate() {
                sctr_update(&mut t[meta.h[j] as usize], taken, WEIGHT_MIN, WEIGHT_MAX);
            }
        }
    }

    fn update_history(&mut self, _h: &History, _pc: Addr, taken: bool) {
        for k in (1..HIST_WORDS).rev() {
            self.hist[k] = (self.hist[k] << 1) | (self.hist[k - 1] >> 63);
        }
        self.hist[0] = (self.hist[0] << 1) | taken as u64;
    }

    fn checkpoint(&mut self) {
        self.saved = self.hist;
    }

    fn restore(&mut self) {
        self.hist = self.saved;
    }

    fn save_history(&mut self, slot: usize) {
        slot_save(&mut self.slots, slot, &self.hist);
    }

    fn load_history(&mut self, slot: usize) {
        slot_load(&self.slots, slot, &mut self.hist);
    }
}
