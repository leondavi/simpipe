//! PC-indexed stride prefetcher: a direct-mapped table indexed by the PC
//! remembers each instruction's last address and stride; after the same
//! non-zero stride repeats (2-bit confidence of at least 2) it prefetches
//! the next `degree` addresses along it. It trains on every demand access.

use super::{Access, Geometry, Params, PrefetchPolicy, Throttle};
use crate::types::Addr;

#[derive(Clone, Copy)]
struct Entry {
    pc: u64,
    last: u64,
    stride: i64,
    confidence: u8,
}

#[derive(Clone)]
pub struct Stride {
    degree: u32,
    table: Vec<Entry>,
}

pub fn build(p: &Params, _: &Geometry) -> Result<Box<dyn PrefetchPolicy>, String> {
    p.only(&["degree", "table"])?;
    let degree = p.int("degree", 2, 1, 8)?;
    let n = p.int("table", 64, 1, 1 << 20)? as usize;
    Ok(Box::new(Stride { degree, table: vec![Entry { pc: u64::MAX, last: 0, stride: 0, confidence: 0 }; n] }))
}

impl PrefetchPolicy for Stride {
    fn on_access(&mut self, a: &Access, _: &mut Throttle, out: &mut Vec<Addr>) {
        let n = self.table.len();
        let e = &mut self.table[((a.pc >> 2) as usize) % n];
        if e.pc != a.pc {
            *e = Entry { pc: a.pc, last: a.addr, stride: 0, confidence: 0 };
            return;
        }
        // Addresses are physical and may use all 64 bits (`random_4k`
        // frames): strides and targets wrap.
        let stride = a.addr.wrapping_sub(e.last) as i64;
        if stride != 0 && stride == e.stride {
            e.confidence = (e.confidence + 1).min(3);
        } else {
            e.confidence = e.confidence.saturating_sub(1);
            e.stride = stride;
        }
        e.last = a.addr;
        if e.confidence >= 2 {
            out.extend((1..=self.degree as i64).map(|d| a.addr.wrapping_add(e.stride.wrapping_mul(d) as u64)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(addr: u64) -> Access {
        Access { addr, line: addr >> 6, pc: 0x1000, now: 0, miss_or_tag: true, line_bytes: 64 }
    }

    fn prefetches(addrs: &[u64]) -> Vec<Addr> {
        let map = serde_json::Map::new();
        let mut p = build(&Params::new("stride", &map), &Geometry { sets: 64, ways: 8, line_bytes: 64 }).unwrap();
        let (mut t, mut out) = (Throttle::new(false), Vec::new());
        for &a in addrs {
            out.clear();
            p.on_access(&access(a), &mut t, &mut out);
        }
        out
    }

    /// Physical addresses span all 64 bits with `random_4k` frames: a
    /// stride between pages far apart, or a target past the top of the
    /// address space, wraps (it overflowed: a panic with overflow checks).
    #[test]
    fn strides_and_targets_wrap_around_the_address_space() {
        // A stride of 2^63, twice that wraps to 0.
        let far = 0x8000_0000_0000_0010;
        assert_eq!(prefetches(&[0x10, far, 0x10, far]), [0x10, far]);
        // A stride repeated near the top runs past it into low addresses.
        let top = u64::MAX - 0xff;
        assert_eq!(prefetches(&[top - 0x300, top - 0x200, top - 0x100, top]), [0, 0x100]);
        // Downwards past 0.
        assert_eq!(prefetches(&[0x300, 0x200, 0x100, 0]), [u64::MAX - 0xff, u64::MAX - 0x1ff]);
    }
}
