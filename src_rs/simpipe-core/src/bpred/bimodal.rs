//! Bimodal predictor: a table of 2-bit counters indexed by the branch PC.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct Bimodal {
    pht: Vec<u8>,
}

impl Bimodal {
    pub fn new(cfg: &BpredConfig) -> Self {
        Bimodal { pht: vec![1; 1 << cfg.table_bits.clamp(4, 24)] }
    }
}

impl DirPredictor for Bimodal {
    fn predict(&self, _h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        let i = pht_index(self.pht.len(), pc, 0);
        meta.w[0] = i as u32;
        self.pht[i] >= 2
    }
    fn train(&mut self, _pc: Addr, taken: bool, meta: &PredMeta) {
        ctr_update(&mut self.pht[meta.w[0] as usize], taken, 3);
    }
}

/// Index of a power-of-two pattern table of `len` entries: the PC XOR the
/// history, where history longer than the index is XOR-folded so every
/// history bit contributes.
#[inline]
pub(super) fn pht_index(len: usize, pc: Addr, hist: u64) -> usize {
    let bits = len.trailing_zeros();
    (pc_index(pc, bits) ^ fold(hist, bits) as usize) & (len - 1)
}
