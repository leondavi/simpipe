//! Static predictor: backward taken, forward not taken.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct Btfn;

impl Btfn {
    pub fn new(_cfg: &BpredConfig) -> Self {
        Btfn
    }
}

impl DirPredictor for Btfn {
    fn predict(&self, _h: &History, pc: Addr, info: &BranchInfo, _meta: &mut PredMeta) -> bool {
        info.target < pc
    }
    fn train(&mut self, _pc: Addr, _taken: bool, _meta: &PredMeta) {}
}
