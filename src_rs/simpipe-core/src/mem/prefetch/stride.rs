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
        let stride = a.addr as i64 - e.last as i64;
        if stride != 0 && stride == e.stride {
            e.confidence = (e.confidence + 1).min(3);
        } else {
            e.confidence = e.confidence.saturating_sub(1);
            e.stride = stride;
        }
        e.last = a.addr;
        if e.confidence >= 2 {
            out.extend((1..=self.degree as i64).map(|d| (a.addr as i64 + e.stride * d) as u64));
        }
    }
}
