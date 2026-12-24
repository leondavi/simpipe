//! Local/global tournament predictor: a per-branch local-history predictor
//! and a global-history predictor, with a chooser indexed by global history.

use super::api::*;
use super::bimodal::pht_index;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct Tournament {
    local_hist: Vec<u16>,
    local_pht: Vec<u8>,
    global: Vec<u8>,
    chooser: Vec<u8>,
    hist_mask: u64,
}

impl Tournament {
    pub fn new(cfg: &BpredConfig) -> Self {
        let n = 1usize << cfg.table_bits.clamp(4, 24);
        Tournament {
            local_hist: vec![0; 1024],
            local_pht: vec![1; 1024],
            global: vec![1; n],
            chooser: vec![2; n],
            hist_mask: (1u64 << cfg.history_bits.clamp(1, 63)) - 1,
        }
    }
}

impl DirPredictor for Tournament {
    fn predict(&self, h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        let li = pc_index(pc, self.local_hist.len().trailing_zeros());
        let lh = self.local_hist[li] as usize & (self.local_pht.len() - 1);
        let local = self.local_pht[lh] >= 2;
        let g = h.ghr & self.hist_mask;
        let gi = pht_index(self.global.len(), 0, g);
        let global = self.global[gi] >= 2;
        let ci = (g as usize) & (self.chooser.len() - 1);
        meta.w[..4].copy_from_slice(&[li as u32, lh as u32, gi as u32, ci as u32]);
        if self.chooser[ci] >= 2 {
            global
        } else {
            local
        }
    }
    fn train(&mut self, _pc: Addr, taken: bool, meta: &PredMeta) {
        let [li, lh, gi, ci] = [meta.w[0], meta.w[1], meta.w[2], meta.w[3]].map(|x| x as usize);
        let local = self.local_pht[lh] >= 2;
        let global = self.global[gi] >= 2;
        if local != global {
            ctr_update(&mut self.chooser[ci], global == taken, 3);
        }
        ctr_update(&mut self.local_pht[lh], taken, 3);
        ctr_update(&mut self.global[gi], taken, 3);
        self.local_hist[li] = (self.local_hist[li] << 1) | taken as u16;
    }
}
