//! gshare: 2-bit counters indexed by the branch PC XOR the global history.

use super::api::*;
use super::bimodal::pht_index;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct Gshare {
    pht: Vec<u8>,
    hist_mask: u64,
}

impl Gshare {
    pub fn new(cfg: &BpredConfig) -> Self {
        Gshare { pht: vec![1; 1 << cfg.table_bits.clamp(4, 24)], hist_mask: (1u64 << cfg.history_bits.clamp(1, 63)) - 1 }
    }
}

impl DirPredictor for Gshare {
    fn predict(&self, h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        let i = pht_index(self.pht.len(), pc, h.ghr & self.hist_mask);
        meta.w[0] = i as u32;
        self.pht[i] >= 2
    }
    fn train(&mut self, _pc: Addr, taken: bool, meta: &PredMeta) {
        ctr_update(&mut self.pht[meta.w[0] as usize], taken, 3);
    }
}
