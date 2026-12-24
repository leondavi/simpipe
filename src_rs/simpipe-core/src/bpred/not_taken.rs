//! Static predictor: always not taken.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct NotTaken;

impl NotTaken {
    pub fn new(_cfg: &BpredConfig) -> Self {
        NotTaken
    }
}

impl DirPredictor for NotTaken {
    fn predict(&self, _h: &History, _pc: Addr, _info: &BranchInfo, _meta: &mut PredMeta) -> bool {
        false
    }
    fn train(&mut self, _pc: Addr, _taken: bool, _meta: &PredMeta) {}
}
