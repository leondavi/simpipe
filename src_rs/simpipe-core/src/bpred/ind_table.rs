//! Indirect-target table indexed by the branch PC XOR the path history of
//! recent taken-branch targets; one target per entry.

use super::api::*;
use super::BpredConfig;
use crate::types::Addr;

#[derive(Clone)]
pub struct PathTable {
    table: Vec<(Addr, Addr)>,
}

impl PathTable {
    pub fn new(cfg: &BpredConfig) -> Self {
        PathTable { table: vec![(Addr::MAX, 0); 1 << cfg.indirect_bits.clamp(2, 20)] }
    }
}

impl IndirectPredictor for PathTable {
    fn predict(&self, h: &History, pc: Addr, meta: &mut PredMeta) -> Option<Addr> {
        let idx = (((pc >> 1) ^ h.path) as usize) & (self.table.len() - 1);
        meta.w[0] = idx as u32;
        let e = self.table[idx];
        (e.0 == pc).then_some(e.1)
    }
    fn train(&mut self, pc: Addr, target: Addr, meta: &PredMeta) {
        self.table[meta.w[0] as usize] = (pc, target);
    }
}
