//! Checkpoint state of guest memory (see [`crate::checkpoint`]): the mapped
//! regions and every allocated page. The protections (strict mode, page
//! limit) are configuration, set again by whoever restores the memory.

use super::*;
use crate::checkpoint::{Dec, Enc, TAG_MEM};
use crate::types::{SimError, SimResult};

impl GuestMemory {
    pub(crate) fn save_checkpoint(&self, e: &mut Enc) {
        e.tag(TAG_MEM);
        e.u64(self.image_lo);
        e.u64(self.image_hi);
        e.u64(self.regions.len() as u64);
        for (s, end) in &self.regions {
            e.u64(*s);
            e.u64(*end);
        }
        let mut vpns: Vec<(u64, usize)> = self.pages.iter().map(|(&v, &i)| (v, i)).collect();
        vpns.sort_unstable();
        e.u64(vpns.len() as u64);
        for (vpn, i) in vpns {
            e.u64(vpn);
            e.raw(&self.store[i][..]);
        }
    }

    pub(crate) fn restore_checkpoint(d: &mut Dec) -> SimResult<Self> {
        d.tag(TAG_MEM)?;
        let mut m = GuestMemory::new();
        m.image_lo = d.u64()?;
        m.image_hi = d.u64()?;
        let n = d.len(16)?;
        for _ in 0..n {
            let (s, end) = (d.u64()?, d.u64()?);
            if s & PAGE_MASK != 0 || end & PAGE_MASK != 0 || end <= s {
                return Err(SimError::Load("checkpoint: invalid memory region".into()));
            }
            m.regions.insert(s, end);
        }
        let n = d.len(8 + PAGE_SIZE)?;
        for _ in 0..n {
            let vpn = d.u64()?;
            if vpn > u64::MAX >> PAGE_BITS || m.pages.contains_key(&vpn) {
                return Err(SimError::Load("checkpoint: invalid page number".into()));
            }
            let i = m.alloc(vpn << PAGE_BITS);
            m.store[i].copy_from_slice(d.raw(PAGE_SIZE)?);
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_roundtrips_pages_and_regions() {
        let mut m = GuestMemory::new();
        m.map_region(0x1000, 0x3000);
        m.map_region(0x10_0000, 0x1000);
        m.write_u64(0x1ff8, 0x0123_4567_89ab_cdef); // crosses into page 2
        m.write_bytes(0x10_0000, b"checkpoint");
        m.image_lo = 0x1000;
        m.image_hi = 0x4000;
        let mut e = Enc::default();
        m.save_checkpoint(&mut e);
        let mut r = GuestMemory::restore_checkpoint(&mut Dec::new(&e.buf)).unwrap();
        assert_eq!(r.read_u64(0x1ff8), 0x0123_4567_89ab_cdef);
        let mut b = [0u8; 10];
        r.read_bytes(0x10_0000, &mut b);
        assert_eq!(&b, b"checkpoint");
        assert_eq!(r.num_pages(), m.num_pages());
        assert_eq!(r.regions, m.regions);
        assert_eq!((r.image_lo, r.image_hi), (0x1000, 0x4000));
        // Saving the restored memory gives the same bytes.
        let mut e2 = Enc::default();
        r.save_checkpoint(&mut e2);
        assert_eq!(e.buf, e2.buf);
    }
}
