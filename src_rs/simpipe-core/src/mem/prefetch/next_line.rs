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
        // Wrong-path and `random_4k` addresses may be near the top: wrap.
        out.extend((1..=self.degree as u64).map(|d| a.line.wrapping_add(d).wrapping_mul(lb)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A miss in the last line of the address space (a wrong-path load
    /// from a garbage address, or a `random_4k` frame) prefetches lines
    /// that wrap to address 0 (it overflowed: a panic with overflow checks).
    #[test]
    fn targets_wrap_around_the_address_space() {
        let map = serde_json::Map::new();
        let m: serde_json::Map<String, serde_json::Value> = [("degree".to_string(), 2.into())].into_iter().collect();
        for (params, want) in [(&map, vec![0]), (&m, vec![0, 64])] {
            let mut p = build(&Params::new("next_line", params), &Geometry { sets: 64, ways: 8, line_bytes: 64 }).unwrap();
            let addr = u64::MAX - 7;
            let a = Access { addr, line: addr >> 6, pc: 0, now: 0, miss_or_tag: true, line_bytes: 64 };
            let mut out = Vec::new();
            p.on_access(&a, &mut Throttle::new(false), &mut out);
            assert_eq!(out, want);
        }
    }
}
