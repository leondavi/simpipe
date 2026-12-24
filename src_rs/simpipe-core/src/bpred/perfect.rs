//! Oracle direction predictor (upper-bound studies): the functional
//! frontend knows the outcome.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct Perfect;

impl Perfect {
    pub fn new(_cfg: &BpredConfig) -> Self {
        Perfect
    }
}

impl DirPredictor for Perfect {
    fn predict(&self, _h: &History, _pc: Addr, info: &BranchInfo, _meta: &mut PredMeta) -> bool {
        info.taken
    }
    fn train(&mut self, _pc: Addr, _taken: bool, _meta: &PredMeta) {}
}
