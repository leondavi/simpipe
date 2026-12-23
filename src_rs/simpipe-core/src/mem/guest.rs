//! Sparse, paged guest memory used by functional frontends.
//!
//! Pages are allocated lazily on first write (reads of untouched memory
//! return zero). A small direct-mapped software TLB keeps the hot path to a
//! couple of compares and an indexed load.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub const PAGE_BITS: u32 = 12;
pub const PAGE_SIZE: usize = 1 << PAGE_BITS;
const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;
const TLB_ENTRIES: usize = 64;

/// Fast multiplicative hasher for page numbers (keys are already well spread).
#[derive(Default, Clone, Copy)]
pub struct PageHasher(u64);
impl Hasher for PageHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<PageHasher>>;

type Page = Box<[u8; PAGE_SIZE]>;

#[derive(Clone)]
pub struct GuestMemory {
    pages: FastMap<u64, usize>,
    store: Vec<Page>,
    tlb_tag: [u64; TLB_ENTRIES],
    tlb_idx: [usize; TLB_ENTRIES],
    /// Lowest/highest address written by the loader (informational).
    pub image_lo: u64,
    pub image_hi: u64,
}

impl Default for GuestMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestMemory {
    pub fn new() -> Self {
        GuestMemory {
            pages: FastMap::default(),
            store: Vec::new(),
            tlb_tag: [u64::MAX; TLB_ENTRIES],
            tlb_idx: [0; TLB_ENTRIES],
            image_lo: u64::MAX,
            image_hi: 0,
        }
    }

    pub fn num_pages(&self) -> usize {
        self.store.len()
    }

    #[inline(always)]
    fn lookup(&mut self, vpn: u64) -> Option<usize> {
        let slot = (vpn as usize) & (TLB_ENTRIES - 1);
        if self.tlb_tag[slot] == vpn {
            return Some(self.tlb_idx[slot]);
        }
        let idx = *self.pages.get(&vpn)?;
        self.tlb_tag[slot] = vpn;
        self.tlb_idx[slot] = idx;
        Some(idx)
    }

    #[inline(always)]
    fn lookup_or_alloc(&mut self, vpn: u64) -> usize {
        if let Some(i) = self.lookup(vpn) {
            return i;
        }
        let idx = self.store.len();
        self.store.push(Box::new([0u8; PAGE_SIZE]));
        self.pages.insert(vpn, idx);
        let slot = (vpn as usize) & (TLB_ENTRIES - 1);
        self.tlb_tag[slot] = vpn;
        self.tlb_idx[slot] = idx;
        idx
    }

    /// Immutable lookup that does not touch the TLB (for UI/inspection).
    pub fn peek_u8(&self, addr: u64) -> u8 {
        match self.pages.get(&(addr >> PAGE_BITS)) {
            Some(&i) => self.store[i][(addr & PAGE_MASK) as usize],
            None => 0,
        }
    }

    pub fn peek_bytes(&self, addr: u64, out: &mut [u8]) {
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.peek_u8(addr.wrapping_add(i as u64));
        }
    }

    pub fn is_mapped(&self, addr: u64) -> bool {
        self.pages.contains_key(&(addr >> PAGE_BITS))
    }

    #[inline]
    pub fn read_bytes(&mut self, addr: u64, out: &mut [u8]) {
        let mut a = addr;
        let mut done = 0;
        while done < out.len() {
            let off = (a & PAGE_MASK) as usize;
            let n = (PAGE_SIZE - off).min(out.len() - done);
            match self.lookup(a >> PAGE_BITS) {
                Some(i) => out[done..done + n].copy_from_slice(&self.store[i][off..off + n]),
                None => out[done..done + n].fill(0),
            }
            done += n;
            a = a.wrapping_add(n as u64);
        }
    }

    #[inline]
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) {
        let mut a = addr;
        let mut done = 0;
        while done < data.len() {
            let off = (a & PAGE_MASK) as usize;
            let n = (PAGE_SIZE - off).min(data.len() - done);
            let i = self.lookup_or_alloc(a >> PAGE_BITS);
            self.store[i][off..off + n].copy_from_slice(&data[done..done + n]);
            done += n;
            a = a.wrapping_add(n as u64);
        }
    }

    /// Load an image segment (tracks image bounds).
    pub fn load_segment(&mut self, addr: u64, data: &[u8], mem_size: u64) {
        self.write_bytes(addr, data);
        if mem_size as usize > data.len() {
            let zeros = vec![0u8; mem_size as usize - data.len()];
            self.write_bytes(addr + data.len() as u64, &zeros);
        }
        self.image_lo = self.image_lo.min(addr);
        self.image_hi = self.image_hi.max(addr + mem_size.max(data.len() as u64));
    }

    #[inline(always)]
    fn read_n<const N: usize>(&mut self, addr: u64) -> [u8; N] {
        let off = (addr & PAGE_MASK) as usize;
        let mut buf = [0u8; N];
        if off + N <= PAGE_SIZE {
            if let Some(i) = self.lookup(addr >> PAGE_BITS) {
                buf.copy_from_slice(&self.store[i][off..off + N]);
            }
        } else {
            self.read_bytes(addr, &mut buf);
        }
        buf
    }

    #[inline(always)]
    fn write_n<const N: usize>(&mut self, addr: u64, v: [u8; N]) {
        let off = (addr & PAGE_MASK) as usize;
        if off + N <= PAGE_SIZE {
            let i = self.lookup_or_alloc(addr >> PAGE_BITS);
            self.store[i][off..off + N].copy_from_slice(&v);
        } else {
            self.write_bytes(addr, &v);
        }
    }

    #[inline(always)]
    pub fn read_u8(&mut self, a: u64) -> u8 {
        self.read_n::<1>(a)[0]
    }
    #[inline(always)]
    pub fn read_u16(&mut self, a: u64) -> u16 {
        u16::from_le_bytes(self.read_n::<2>(a))
    }
    #[inline(always)]
    pub fn read_u32(&mut self, a: u64) -> u32 {
        u32::from_le_bytes(self.read_n::<4>(a))
    }
    #[inline(always)]
    pub fn read_u64(&mut self, a: u64) -> u64 {
        u64::from_le_bytes(self.read_n::<8>(a))
    }
    #[inline(always)]
    pub fn write_u8(&mut self, a: u64, v: u8) {
        self.write_n::<1>(a, [v])
    }
    #[inline(always)]
    pub fn write_u16(&mut self, a: u64, v: u16) {
        self.write_n::<2>(a, v.to_le_bytes())
    }
    #[inline(always)]
    pub fn write_u32(&mut self, a: u64, v: u32) {
        self.write_n::<4>(a, v.to_le_bytes())
    }
    #[inline(always)]
    pub fn write_u64(&mut self, a: u64, v: u64) {
        self.write_n::<8>(a, v.to_le_bytes())
    }

    /// Read `size` bytes (1,2,4,8) zero-extended.
    #[inline]
    pub fn read_sized(&mut self, a: u64, size: u8) -> u64 {
        match size {
            1 => self.read_u8(a) as u64,
            2 => self.read_u16(a) as u64,
            4 => self.read_u32(a) as u64,
            _ => self.read_u64(a),
        }
    }

    #[inline]
    pub fn write_sized(&mut self, a: u64, size: u8, v: u64) {
        match size {
            1 => self.write_u8(a, v as u8),
            2 => self.write_u16(a, v as u16),
            4 => self.write_u32(a, v as u32),
            _ => self.write_u64(a, v),
        }
    }

    pub fn read_cstr(&mut self, addr: u64, max: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..max as u64 {
            let b = self.read_u8(addr + i);
            if b == 0 {
                break;
            }
            out.push(b);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rw_roundtrip_and_cross_page() {
        let mut m = GuestMemory::new();
        m.write_u64(0x1000 - 3, 0x1122_3344_5566_7788);
        assert_eq!(m.read_u64(0x1000 - 3), 0x1122_3344_5566_7788);
        assert_eq!(m.read_u8(0x1000), 0x55);
        assert_eq!(m.read_u32(0x9999_0000), 0);
        m.write_u16(0xdead_beef, 0xabcd);
        assert_eq!(m.read_sized(0xdead_beef, 2), 0xabcd);
    }
}
