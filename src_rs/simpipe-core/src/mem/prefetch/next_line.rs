//! Tagged next-line prefetcher: on a demand miss, or on the first demand
//! hit to a prefetched line (the tag), prefetch the next `degree` lines.
//! It follows the accuracy throttle.

use super::{Access, Geometry, Params, PrefetchPolicy, Throttle};
use crate::types::Addr;

#[derive(Clone)]
pub struct NextLine {
    degree: u32,
}

pub fn build(p: &Params, _: &Geometry) -> Result<Box<dyn PrefetchPolicy>, String> {
    p.only(&["degree"])?;
    Ok(Box::new(NextLine { degree: p.int("degree", 1, 1, 64)? }))
}

impl PrefetchPolicy for NextLine {
    fn on_access(&mut self, a: &Access, throttle: &mut Throttle, out: &mut Vec<Addr>) {
        if !a.miss_or_tag || !throttle.allows() {
            return;
        }
        let lb = a.line_bytes as u64;
        out.extend((1..=self.degree as u64).map(|d| (a.line + d) * lb));
    }
}
