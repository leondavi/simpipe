//! Sparse, paged guest memory used by functional frontends.
//!
//! Pages are allocated lazily on first write (reads of untouched memory
//! return zero). A small direct-mapped software TLB keeps the hot path to a
//! couple of compares and an indexed load.
//!
//! The memory also keeps the guest's address-space layout (ELF segments,
//! stack, heap, mmaps; see [`GuestMemory::map_region`]) and two optional
//! protections, both checked only off the hot path, when a page is not
//! allocated yet:
//! - strict mode ([`GuestMemory::set_strict`]) records a fault for an access
//!   to a page outside every region (a null or wild pointer);
//! - a page limit ([`GuestMemory::set_max_pages`]) records a fault instead
//!   of allocating host memory without bound.
//!
//! A fault does not interrupt the access (reads return zero, writes are
//! dropped): the frontend collects it with [`GuestMemory::take_fault`] after
//! the instruction and stops with an error.
//!
//! Speculative mode ([`GuestMemory::spec_begin`] / [`GuestMemory::spec_end`])
//! lets a frontend execute instructions on a wrong path: writes do not touch
//! the memory but go to a store overlay ([`SpecStores`]) that reads of the
//! same wrong path see, writes that would allocate a page fault instead, and
//! `spec_end` drops the overlay. The memory itself never holds a wrong-path
//! byte, so the threads of a multithreaded process, which share one memory,
//! never observe another thread's wrong path: the overlay belongs to the
//! wrong path and moves with its thread ([`GuestMemory::spec_take`]).

use std::collections::{BTreeMap, HashMap};

mod ckpt;
use std::hash::{BuildHasherDefault, Hasher};

pub const PAGE_BITS: u32 = 12;
pub const PAGE_SIZE: usize = 1 << PAGE_BITS;
const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;
const TLB_ENTRIES: usize = 64;
/// Set on every valid TLB tag while the memory is in speculative mode, so
/// that the fast paths of the plain accessors (which compare the tag with
/// the bare page number) miss and the accesses take the path that applies
/// the store overlay. Page numbers are below 2^52, so the bit is free.
const SPEC_TAG: u64 = 1 << 63;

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

/// Default guest memory limit: 8 GiB of allocated pages.
pub const DEFAULT_MAX_PAGES: usize = (8 << 30) >> PAGE_BITS;

/// An invalid guest memory access (see [`GuestMemory::take_fault`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemFault {
    /// Strict mode: an access to a page outside every mapped region.
    Unmapped { addr: u64, write: bool },
    /// Allocating the page at `addr` would exceed the memory limit.
    Limit { addr: u64, max_pages: usize },
    /// A speculative write (see [`GuestMemory::spec_begin`]) to a page that
    /// is not allocated: the wrong path stops there.
    Speculative { addr: u64 },
}

impl MemFault {
    /// The simulation error for this fault in the instruction at `pc`.
    pub fn error(self, pc: u64) -> crate::types::SimError {
        use crate::types::SimError;
        match self {
            MemFault::Unmapped { addr, .. } | MemFault::Speculative { addr } => SimError::MemoryFault { pc, addr },
            MemFault::Limit { max_pages, .. } => {
                SimError::MemoryLimit { pc, mb: (max_pages as u64) << PAGE_BITS >> 20 }
            }
        }
    }
}

#[derive(Clone)]
pub struct GuestMemory {
    pages: FastMap<u64, usize>,
    store: Vec<Page>,
    /// Indices of zeroed pages in `store` released by `unmap_range`.
    free: Vec<usize>,
    tlb_tag: [u64; TLB_ENTRIES],
    tlb_idx: [usize; TLB_ENTRIES],
    /// Lowest/highest address written by the loader (informational).
    pub image_lo: u64,
    pub image_hi: u64,
    /// The guest's mapped regions, page-aligned: start -> end.
    regions: BTreeMap<u64, u64>,
    /// Fault on accesses outside `regions`.
    strict: bool,
    /// Most pages that may be allocated.
    max_pages: usize,
    /// Pages' worth of memory the program holds outside its pages (the
    /// files it wrote), which count against `max_pages` too.
    reserved_pages: usize,
    /// First invalid access not yet collected by `take_fault`.
    fault: Option<MemFault>,
    /// Page that absorbs writes refused by the limit or strict mode.
    sink: Option<usize>,
    /// Speculative mode: the wrong path's store overlay (see `spec_begin`).
    spec: Option<Box<SpecStores>>,
}

/// The stores of a wrong path, in program order: they overlay the memory
/// for the reads of the same wrong path and are dropped when it ends.
#[derive(Clone, Debug, Default)]
pub struct SpecStores {
    /// (address, offset into `bytes`, length).
    stores: Vec<(u64, u32, u32)>,
    bytes: Vec<u8>,
}

impl SpecStores {
    /// Overlay the stores that overlap `[addr, addr + out.len())`, oldest
    /// first so the newest wins.
    fn overlay(&self, addr: u64, out: &mut [u8]) {
        let end = addr.wrapping_add(out.len() as u64);
        for &(a, off, len) in &self.stores {
            let e = a.wrapping_add(len as u64);
            if a < end && addr < e {
                let lo = a.max(addr);
                let hi = e.min(end);
                let src = off as usize + (lo - a) as usize;
                let dst = (lo - addr) as usize;
                let n = (hi - lo) as usize;
                out[dst..dst + n].copy_from_slice(&self.bytes[src..src + n]);
            }
        }
    }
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
            free: Vec::new(),
            tlb_tag: [u64::MAX; TLB_ENTRIES],
            tlb_idx: [0; TLB_ENTRIES],
            image_lo: u64::MAX,
            image_hi: 0,
            regions: BTreeMap::new(),
            strict: false,
            max_pages: DEFAULT_MAX_PAGES,
            reserved_pages: 0,
            fault: None,
            sink: None,
            spec: None,
        }
    }

    /// Enter speculative mode: from now on writes go to a store overlay
    /// that reads see, instead of the memory, and a write to a page that is
    /// not allocated faults ([`MemFault::Speculative`]) instead.
    pub fn spec_begin(&mut self) {
        debug_assert!(self.spec.is_none(), "nested speculation");
        self.set_spec(Some(Box::default()));
    }

    /// Enter (`Some`) or leave (`None`) speculative mode, keeping the TLB
    /// tags in step: in speculative mode every valid tag carries
    /// [`SPEC_TAG`], outside it none does.
    #[inline]
    fn set_spec(&mut self, sp: Option<Box<SpecStores>>) {
        if sp.is_some() != self.spec.is_some() {
            for t in self.tlb_tag.iter_mut() {
                if *t != u64::MAX {
                    *t ^= SPEC_TAG;
                }
            }
        }
        self.spec = sp;
    }

    /// The tag a TLB entry for `vpn` carries in the current mode.
    #[inline(always)]
    fn tlb_key(&self, vpn: u64) -> u64 {
        if self.spec.is_some() {
            vpn | SPEC_TAG
        } else {
            vpn
        }
    }

    /// Leave speculative mode and drop the overlay. Calls `written` with the
    /// address and length of each wrong-path write (for decode caches that
    /// may hold instructions decoded from them), and drops any fault the
    /// speculative accesses recorded.
    pub fn spec_end(&mut self, mut written: impl FnMut(u64, u64)) {
        let Some(sp) = self.spec_take() else { return };
        for &(addr, _, len) in &sp.stores {
            written(addr, len as u64);
        }
        self.fault = None;
    }

    /// In speculative mode (see [`GuestMemory::spec_begin`]).
    #[inline(always)]
    pub fn in_spec(&self) -> bool {
        self.spec.is_some()
    }

    /// Take the store overlay out (the memory leaves speculative mode
    /// without dropping it), so that it can follow its thread while other
    /// threads use the memory; [`GuestMemory::spec_put`] puts it back.
    pub fn spec_take(&mut self) -> Option<Box<SpecStores>> {
        let sp = self.spec.take();
        if sp.is_some() {
            for t in self.tlb_tag.iter_mut() {
                if *t != u64::MAX {
                    *t ^= SPEC_TAG;
                }
            }
        }
        sp
    }

    /// Re-enter speculative mode with an overlay from
    /// [`GuestMemory::spec_take`] (`None`: leave it).
    pub fn spec_put(&mut self, sp: Option<Box<SpecStores>>) {
        self.set_spec(sp);
    }

    /// A speculative write: recorded in the overlay if every page it touches
    /// is allocated, else a [`MemFault::Speculative`] fault.
    #[cold]
    #[inline(never)]
    fn spec_write(&mut self, addr: u64, data: &[u8]) {
        let last = addr.wrapping_add(data.len().max(1) as u64 - 1);
        let mut p = addr >> PAGE_BITS;
        loop {
            if !self.pages.contains_key(&p) {
                let at = if p == addr >> PAGE_BITS { addr } else { p << PAGE_BITS };
                self.fault.get_or_insert(MemFault::Speculative { addr: at });
                return;
            }
            if p == last >> PAGE_BITS {
                break;
            }
            p += 1;
        }
        let sp = self.spec.as_mut().expect("speculative mode");
        sp.stores.push((addr, sp.bytes.len() as u32, data.len() as u32));
        sp.bytes.extend_from_slice(data);
    }

    /// Apply the wrong path's stores to the bytes just read at `addr`.
    #[cold]
    #[inline(never)]
    fn spec_read(&self, addr: u64, out: &mut [u8]) {
        if let Some(sp) = &self.spec {
            sp.overlay(addr, out);
        }
    }

    /// Fault on loads and stores to pages outside every mapped region
    /// (ELF segments, stack, heap, mmaps) instead of reading zero or
    /// allocating the page.
    pub fn set_strict(&mut self, on: bool) {
        self.strict = on;
    }

    /// Limit the allocated pages to `n`: allocating more records a
    /// [`MemFault::Limit`] instead (0 = no limit).
    pub fn set_max_pages(&mut self, n: usize) {
        self.max_pages = if n == 0 { usize::MAX } else { n };
    }

    /// Count `bytes` the program holds outside its pages (its files) against
    /// the page limit: pages and those bytes share the budget of
    /// [`GuestMemory::set_max_pages`].
    pub fn set_reserved_bytes(&mut self, bytes: u64) {
        self.reserved_pages = usize::try_from(bytes.div_ceil(PAGE_SIZE as u64)).unwrap_or(usize::MAX);
    }

    /// Bytes the program may hold outside its pages: the page limit less
    /// the pages allocated (`u64::MAX` without a limit).
    pub fn bytes_outside_pages(&self) -> u64 {
        if self.max_pages == usize::MAX {
            return u64::MAX;
        }
        (self.max_pages.saturating_sub(self.num_pages()) as u64).saturating_mul(PAGE_SIZE as u64)
    }

    /// The first invalid access since the last call, if any.
    pub fn take_fault(&mut self) -> Option<MemFault> {
        self.fault.take()
    }

    /// An invalid access is waiting to be collected.
    #[inline(always)]
    pub fn has_fault(&self) -> bool {
        self.fault.is_some()
    }

    /// Collect the waiting fault as the error of the instruction at `pc`.
    #[cold]
    #[inline(never)]
    pub fn fault_error(&mut self, pc: u64) -> crate::types::SimError {
        match self.fault.take() {
            Some(f) => f.error(pc),
            None => crate::types::SimError::Other(format!("no memory fault at pc 0x{pc:x}")),
        }
    }

    /// Mark `[addr, addr + len)` (rounded out to pages) as mapped.
    pub fn map_region(&mut self, addr: u64, len: u64) {
        let lo = addr & !PAGE_MASK;
        let hi = addr.saturating_add(len).saturating_add(PAGE_MASK) & !PAGE_MASK;
        if lo >= hi {
            return;
        }
        let (mut lo, mut hi) = (lo, hi);
        // Absorb every region that overlaps or touches [lo, hi).
        let touching: Vec<(u64, u64)> =
            self.regions.range(..=hi).filter(|(_, &e)| e >= lo).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in touching {
            self.regions.remove(&s);
            lo = lo.min(s);
            hi = hi.max(e);
        }
        self.regions.insert(lo, hi);
    }

    /// Mark the whole pages inside `[addr, addr + len)` as no longer mapped.
    pub fn unmap_region(&mut self, addr: u64, len: u64) {
        let lo = addr.saturating_add(PAGE_MASK) & !PAGE_MASK;
        let hi = addr.saturating_add(len) & !PAGE_MASK;
        if lo >= hi {
            return;
        }
        let hit: Vec<(u64, u64)> = self.regions.range(..hi).filter(|(_, &e)| e > lo).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in hit {
            self.regions.remove(&s);
            if s < lo {
                self.regions.insert(s, lo);
            }
            if e > hi {
                self.regions.insert(hi, e);
            }
        }
    }

    /// The guest may access the `len` bytes at `addr`: the range does not
    /// wrap and, in strict mode, every page of it is in a mapped region or
    /// allocated (a system call given such a range returns `EFAULT`).
    pub fn range_accessible(&self, addr: u64, len: u64) -> bool {
        let Some(end) = addr.checked_add(len) else { return false };
        if !self.strict || len == 0 {
            return true;
        }
        let mut page = addr >> PAGE_BITS;
        while page <= (end - 1) >> PAGE_BITS {
            let a = (page << PAGE_BITS).max(addr);
            if !self.in_region(a) && !self.is_mapped(a) {
                return false;
            }
            page += 1;
        }
        true
    }

    /// Every byte of `[addr, addr + len)` lies in a mapped region or an
    /// allocated page, whether or not strict mode is on (a system call that
    /// loops over a guest-sized buffer checks this first). Steps over whole
    /// regions, so a huge range costs at most one step per allocated page
    /// outside the regions.
    pub fn range_mapped(&self, addr: u64, len: u64) -> bool {
        let Some(end) = addr.checked_add(len) else { return false };
        let mut a = addr;
        while a < end {
            if let Some((_, &e)) = self.regions.range(..=a).next_back().filter(|(_, &e)| a < e) {
                a = e;
            } else if self.is_mapped(a) {
                match ((a >> PAGE_BITS) + 1).checked_mul(PAGE_SIZE as u64) {
                    Some(next) => a = next,
                    None => break,
                }
            } else {
                return false;
            }
        }
        true
    }

    /// Page numbers of the allocated pages overlapping `[addr, addr + len)`,
    /// in increasing order. Every other byte of the range reads as zero.
    pub fn allocated_pages(&self, addr: u64, len: u64) -> Vec<u64> {
        if len == 0 {
            return Vec::new();
        }
        let (lo, hi) = (addr >> PAGE_BITS, addr.saturating_add(len - 1) >> PAGE_BITS);
        let mut v: Vec<u64> = self.pages.keys().copied().filter(|p| (lo..=hi).contains(p)).collect();
        v.sort_unstable();
        v
    }

    /// `addr` lies in a mapped region.
    pub fn in_region(&self, addr: u64) -> bool {
        self.regions.range(..=addr).next_back().is_some_and(|(_, &e)| addr < e)
    }

    /// Strict mode: record a fault for an access to an unallocated page
    /// outside every region. Returns true when the access is refused.
    #[cold]
    fn refuse(&mut self, addr: u64, write: bool) -> bool {
        if self.strict && !self.in_region(addr) {
            self.fault.get_or_insert(MemFault::Unmapped { addr, write });
            return true;
        }
        false
    }

    /// The page absorbing refused writes.
    #[cold]
    fn sink(&mut self) -> usize {
        match self.sink {
            Some(i) => i,
            None => {
                self.store.push(Box::new([0u8; PAGE_SIZE]));
                let i = self.store.len() - 1;
                self.sink = Some(i);
                i
            }
        }
    }

    /// Number of allocated (mapped) pages.
    pub fn num_pages(&self) -> usize {
        self.store.len() - self.free.len() - self.sink.is_some() as usize
    }

    /// Unmap `[addr, addr + len)`: pages entirely inside the range are
    /// released (and recycled by later allocations) and the parts of partially
    /// covered pages are zeroed, so the whole range reads as zero afterwards.
    pub fn unmap_range(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let first_full = addr.div_ceil(PAGE_SIZE as u64);
        let end_full = end >> PAGE_BITS; // exclusive

        // Partial pages at either end.
        let zero_part = |m: &mut Self, lo: u64, hi: u64| {
            if lo < hi {
                if let Some(i) = m.lookup(lo >> PAGE_BITS) {
                    let off = (lo & PAGE_MASK) as usize;
                    m.store[i][off..off + (hi - lo) as usize].fill(0);
                }
            }
        };
        if first_full > end_full {
            // The range lies inside a single page.
            zero_part(self, addr, end);
            return;
        }
        zero_part(self, addr, first_full << PAGE_BITS);
        zero_part(self, end_full << PAGE_BITS, end);
        let victims: Vec<u64> = if end_full - first_full > self.pages.len() as u64 {
            self.pages.keys().copied().filter(|v| (first_full..end_full).contains(v)).collect()
        } else {
            (first_full..end_full).filter(|v| self.pages.contains_key(v)).collect()
        };
        for vpn in victims {
            if let Some(i) = self.pages.remove(&vpn) {
                self.store[i].fill(0);
                self.free.push(i);
                let slot = (vpn as usize) & (TLB_ENTRIES - 1);
                if self.tlb_tag[slot] & !SPEC_TAG == vpn {
                    self.tlb_tag[slot] = u64::MAX;
                }
            }
        }
    }

    #[inline(always)]
    fn lookup(&mut self, vpn: u64) -> Option<usize> {
        let slot = (vpn as usize) & (TLB_ENTRIES - 1);
        let key = self.tlb_key(vpn);
        if self.tlb_tag[slot] == key {
            return Some(self.tlb_idx[slot]);
        }
        let idx = *self.pages.get(&vpn)?;
        self.tlb_tag[slot] = key;
        self.tlb_idx[slot] = idx;
        Some(idx)
    }

    /// The page of `addr` when an `n`-byte access there stays inside the page
    /// and hits the TLB outside speculative mode: the fast path of the
    /// accessors. `None` sends the access down the general path.
    #[inline(always)]
    fn tlb_hit(&self, addr: u64, n: usize) -> Option<usize> {
        let vpn = addr >> PAGE_BITS;
        let slot = (vpn as usize) & (TLB_ENTRIES - 1);
        if (addr & PAGE_MASK) as usize + n <= PAGE_SIZE && self.tlb_tag[slot] == vpn {
            Some(self.tlb_idx[slot])
        } else {
            None
        }
    }

    /// The page holding `addr`, allocated for a write if needed.
    #[inline(always)]
    fn lookup_or_alloc(&mut self, addr: u64) -> usize {
        match self.lookup(addr >> PAGE_BITS) {
            Some(i) => i,
            None => self.alloc(addr),
        }
    }

    /// Allocate the page holding `addr` (not mapped yet) for a write to
    /// `addr`, unless strict mode or the page limit refuse it: the write then
    /// goes to the sink page.
    #[inline(never)]
    fn alloc(&mut self, addr: u64) -> usize {
        let vpn = addr >> PAGE_BITS;
        if self.refuse(addr, true) {
            return self.sink();
        }
        if self.num_pages().saturating_add(self.reserved_pages) >= self.max_pages {
            self.fault.get_or_insert(MemFault::Limit { addr, max_pages: self.max_pages });
            return self.sink();
        }
        let idx = match self.free.pop() {
            Some(i) => i,
            None => {
                self.store.push(Box::new([0u8; PAGE_SIZE]));
                self.store.len() - 1
            }
        };
        self.pages.insert(vpn, idx);
        let slot = (vpn as usize) & (TLB_ENTRIES - 1);
        self.tlb_tag[slot] = self.tlb_key(vpn);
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

    /// Read `out.len()` bytes at `addr` without touching the TLB (for
    /// UI/inspection); untouched memory reads as zero.
    pub fn peek_bytes(&self, addr: u64, out: &mut [u8]) {
        let mut a = addr;
        let mut done = 0;
        while done < out.len() {
            let off = (a & PAGE_MASK) as usize;
            let n = (PAGE_SIZE - off).min(out.len() - done);
            match self.pages.get(&(a >> PAGE_BITS)) {
                Some(&i) => out[done..done + n].copy_from_slice(&self.store[i][off..off + n]),
                None => out[done..done + n].fill(0),
            }
            done += n;
            a = a.wrapping_add(n as u64);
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
                None => {
                    self.refuse(a, false);
                    out[done..done + n].fill(0)
                }
            }
            done += n;
            a = a.wrapping_add(n as u64);
        }
        if self.spec.is_some() {
            self.spec_read(addr, out);
        }
    }

    #[inline]
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) {
        if self.spec.is_some() {
            return self.spec_write(addr, data);
        }
        let mut a = addr;
        let mut done = 0;
        while done < data.len() {
            let off = (a & PAGE_MASK) as usize;
            let n = (PAGE_SIZE - off).min(data.len() - done);
            let i = self.lookup_or_alloc(a);
            self.store[i][off..off + n].copy_from_slice(&data[done..done + n]);
            done += n;
            a = a.wrapping_add(n as u64);
        }
    }

    /// Load an image segment (tracks image bounds and maps its pages). The
    /// part past `data` (up to `mem_size`) reads as zero: pages already
    /// allocated there are cleared, and no page is allocated for it, so a
    /// large zero-filled segment costs nothing until the program writes it.
    pub fn load_segment(&mut self, addr: u64, data: &[u8], mem_size: u64) {
        let len = mem_size.max(data.len() as u64);
        self.map_region(addr, len);
        self.write_bytes(addr, data);
        if mem_size > data.len() as u64 {
            self.zero_range(addr.wrapping_add(data.len() as u64), mem_size - data.len() as u64);
        }
        self.image_lo = self.image_lo.min(addr);
        self.image_hi = self.image_hi.max(addr.saturating_add(len));
    }

    /// Clear the allocated bytes of `[addr, addr + len)` without allocating
    /// any page (unallocated memory reads as zero already). Costs one step
    /// per page of the range or per allocated page, whichever is fewer.
    pub fn zero_range(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let (first, last) = (addr >> PAGE_BITS, (end - 1) >> PAGE_BITS);
        let mut vpns: Vec<u64> = if last - first >= self.pages.len() as u64 {
            self.pages.keys().copied().filter(|v| (first..=last).contains(v)).collect()
        } else {
            (first..=last).filter(|v| self.pages.contains_key(v)).collect()
        };
        vpns.sort_unstable();
        for vpn in vpns {
            let i = self.pages[&vpn];
            let base = vpn << PAGE_BITS;
            let lo = addr.max(base) - base;
            let hi = end.min(base.saturating_add(PAGE_SIZE as u64)) - base;
            self.store[i][lo as usize..hi as usize].fill(0);
        }
    }

    /// The most bytes the allocated pages may hold (see
    /// [`GuestMemory::set_max_pages`]; `u64::MAX` without a limit).
    pub fn max_bytes(&self) -> u64 {
        if self.max_pages == usize::MAX {
            return u64::MAX;
        }
        (self.max_pages as u64).saturating_mul(PAGE_SIZE as u64)
    }

    #[inline(always)]
    fn read_n<const N: usize>(&mut self, addr: u64) -> [u8; N] {
        let mut buf = [0u8; N];
        if let Some(i) = self.tlb_hit(addr, N) {
            let off = (addr & PAGE_MASK) as usize;
            buf.copy_from_slice(&self.store[i][off..off + N]);
            return buf;
        }
        self.read_n_slow(addr)
    }

    /// [`GuestMemory::read_n`] off its fast path: a TLB miss, an access
    /// crossing a page, or speculative mode.
    #[inline(never)]
    fn read_n_slow<const N: usize>(&mut self, addr: u64) -> [u8; N] {
        let off = (addr & PAGE_MASK) as usize;
        let mut buf = [0u8; N];
        if off + N <= PAGE_SIZE {
            match self.lookup(addr >> PAGE_BITS) {
                Some(i) => buf.copy_from_slice(&self.store[i][off..off + N]),
                None => {
                    self.refuse(addr, false);
                }
            }
            if self.spec.is_some() {
                self.spec_read(addr, &mut buf);
            }
        } else {
            self.read_bytes(addr, &mut buf);
        }
        buf
    }

    #[inline(always)]
    fn write_n<const N: usize>(&mut self, addr: u64, v: [u8; N]) {
        if let Some(i) = self.tlb_hit(addr, N) {
            let off = (addr & PAGE_MASK) as usize;
            self.store[i][off..off + N].copy_from_slice(&v);
            return;
        }
        self.write_n_slow(addr, v)
    }

    /// [`GuestMemory::write_n`] off its fast path.
    #[inline(never)]
    fn write_n_slow<const N: usize>(&mut self, addr: u64, v: [u8; N]) {
        let off = (addr & PAGE_MASK) as usize;
        if self.spec.is_some() {
            return self.spec_write(addr, &v);
        }
        if off + N <= PAGE_SIZE {
            let i = self.lookup_or_alloc(addr);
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

    #[test]
    fn regions_merge_and_split_by_page() {
        let mut m = GuestMemory::new();
        m.map_region(0x1234, 0x10); // page 0x1000
        m.map_region(0x3000, 0x2000); // pages 0x3000, 0x4000
        m.map_region(0x2000, 0x1000); // joins both
        assert_eq!(m.regions.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(0x1000, 0x5000)]);
        assert!(m.in_region(0x1000) && m.in_region(0x4fff) && !m.in_region(0x5000) && !m.in_region(0xfff));
        // Only whole pages are unmapped.
        m.unmap_region(0x2800, 0x1000);
        assert!(m.in_region(0x2fff), "partial pages stay mapped");
        m.unmap_region(0x2000, 0x2000);
        assert_eq!(
            m.regions.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(),
            vec![(0x1000, 0x2000), (0x4000, 0x5000)]
        );
    }

    #[test]
    fn strict_mode_faults_outside_regions_only() {
        let mut m = GuestMemory::new();
        m.load_segment(0x10_000, &[1, 2, 3], 0x2000);
        // Off by default: wild accesses read zero and create pages.
        assert_eq!(m.read_u64(0), 0);
        m.write_u8(0x9000_0000, 7);
        assert_eq!(m.take_fault(), None);
        m.set_strict(true);
        assert_eq!(m.read_u8(0x10_001), 2);
        assert_eq!(m.read_u64(0x11_ff8), 0, "unwritten pages of a region read zero");
        m.write_u8(0x9000_0000, 8); // already allocated
        assert_eq!(m.take_fault(), None);
        assert_eq!(m.read_u32(0x10), 0);
        assert_eq!(m.take_fault(), Some(MemFault::Unmapped { addr: 0x10, write: false }));
        let pages = m.num_pages();
        m.write_u64(0x20_0000, 5);
        assert_eq!(m.take_fault(), Some(MemFault::Unmapped { addr: 0x20_0000, write: true }));
        assert_eq!((m.num_pages(), m.read_u64(0x20_0000)), (pages, 0), "a refused write creates nothing");
        m.take_fault();
        // Only the first fault is kept.
        m.read_u8(1);
        m.read_u8(2);
        assert_eq!(m.take_fault(), Some(MemFault::Unmapped { addr: 1, write: false }));
        // Inspection never faults.
        assert_eq!(m.peek_u8(3), 0);
        assert_eq!(m.take_fault(), None);
    }

    #[test]
    fn zero_filled_segments_allocate_nothing() {
        let mut m = GuestMemory::new();
        // Stale bytes where the zero fill goes are cleared...
        m.write_bytes(0x10_000, &[0xaa; 3 * PAGE_SIZE]);
        let pages = m.num_pages();
        m.load_segment(0x10_000, &[1, 2], 0x10_0000);
        assert_eq!(m.peek_u8(0x10_001), 2);
        assert!((2..3 * PAGE_SIZE as u64).all(|o| m.peek_u8(0x10_000 + o) == 0));
        // ...and the rest of the segment is not allocated.
        assert_eq!(m.num_pages(), pages);
        // A huge zero fill costs no memory and keeps the bounds.
        let mut m = GuestMemory::new();
        m.load_segment(0x1000_0000, &[7; 16], 1 << 40);
        assert_eq!((m.num_pages(), m.peek_u8(0x1000_000f), m.read_u64(0x1000_0000 + (1 << 39))), (1, 7, 0));
        assert_eq!(m.image_hi, 0x1000_0000 + (1 << 40));
        assert_eq!(GuestMemory::new().max_bytes(), 8 << 30);
    }

    #[test]
    fn page_limit_stops_allocation() {
        let mut m = GuestMemory::new();
        m.set_max_pages(4);
        for p in 0..4u64 {
            m.write_u8(p << PAGE_BITS, 1);
        }
        assert_eq!(m.take_fault(), None);
        // Writing a whole range at once stops at the limit too.
        m.write_bytes(0x100_0000, &vec![0xffu8; 64 * PAGE_SIZE]);
        assert_eq!(m.take_fault(), Some(MemFault::Limit { addr: 0x100_0000, max_pages: 4 }));
        assert_eq!(m.num_pages(), 4);
        // Released pages can be allocated again.
        m.unmap_range(0, PAGE_SIZE as u64);
        m.write_u8(0x200_0000, 1);
        assert_eq!((m.take_fault(), m.num_pages()), (None, 4));
        let e = MemFault::Limit { addr: 0, max_pages: 2048 }.error(0x40).to_string();
        assert!(e.contains("limit of 8 MiB") && e.contains("sim.max_guest_mem_mb"), "{e}");
    }

    #[test]
    fn speculative_writes_stay_in_the_overlay() {
        let mut m = GuestMemory::new();
        m.write_bytes(0x1000, &[7u8; 2 * PAGE_SIZE]);
        let pages = m.num_pages();
        let before: Vec<u8> = (0..2 * PAGE_SIZE as u64).map(|i| m.peek_u8(0x1000 + i)).collect();
        m.spec_begin();
        m.write_u64(0x1ffc, 0x1122_3344_5566_7788); // crosses a page boundary
        m.write_u32(0x1100, 0xdead_beef);
        m.write_u32(0x1102, 0x0bad_f00d); // overlaps the previous store
        m.write_bytes(0x2800, &[1u8; 100]);
        // Wrong-path reads see the wrong path's stores, newest last...
        assert_eq!(m.read_u64(0x1ffc), 0x1122_3344_5566_7788);
        assert_eq!(m.read_u32(0x1100), 0xf00d_beef);
        assert_eq!(m.read_u16(0x1104), 0x0bad);
        let mut b = [0u8; 4];
        m.read_bytes(0x27fe, &mut b);
        assert_eq!(b, [7, 7, 1, 1]);
        // ...but the memory itself never holds them.
        assert_eq!(m.peek_u8(0x1100), 7);
        assert_eq!(m.take_fault(), None);
        // A write that would allocate a page faults and allocates nothing.
        m.write_u8(0x9000_0000, 1);
        assert_eq!(m.take_fault(), Some(MemFault::Speculative { addr: 0x9000_0000 }));
        m.write_u16(0x2fff, 0xffff); // half on an unallocated page
        assert_eq!(m.take_fault(), Some(MemFault::Speculative { addr: 0x3000 }));
        assert_eq!(m.read_u8(0x2fff), 7, "a faulting write records nothing");
        // The overlay can leave the memory (another thread runs) and return.
        let sp = m.spec_take();
        assert!(!m.in_spec() && sp.is_some());
        assert_eq!(m.read_u32(0x1100), 0x0707_0707);
        m.spec_put(sp);
        assert_eq!(m.read_u32(0x1100), 0xf00d_beef);
        m.read_u8(0x9000_0000);
        let mut written = Vec::new();
        m.spec_end(|a, n| written.push((a, n)));
        assert_eq!(written, vec![(0x1ffc, 8), (0x1100, 4), (0x1102, 4), (0x2800, 100)]);
        assert!(!m.has_fault() && !m.in_spec());
        let after: Vec<u8> = (0..2 * PAGE_SIZE as u64).map(|i| m.peek_u8(0x1000 + i)).collect();
        assert_eq!(before, after);
        assert_eq!(m.num_pages(), pages);
        assert!(!m.is_mapped(0x9000_0000) && !m.is_mapped(0x3000));
        m.write_u8(0x9000_0000, 1);
        assert_eq!((m.take_fault(), m.read_u8(0x9000_0000)), (None, 1));
    }

    #[test]
    fn unmap_range_zeroes_and_recycles() {
        let mut m = GuestMemory::new();
        let data = vec![0xa5u8; 5 * PAGE_SIZE];
        m.write_bytes(0x10_0000, &data);
        assert_eq!(m.num_pages(), 5);
        // Unmap from the middle of page 0 to the middle of page 3.
        m.unmap_range(0x10_0800, 3 * PAGE_SIZE as u64);
        assert_eq!(m.num_pages(), 3); // pages 1 and 2 released
        assert_eq!(m.read_u8(0x10_07ff), 0xa5);
        assert_eq!(m.read_u8(0x10_0800), 0);
        assert_eq!(m.read_u8(0x10_1800), 0);
        assert_eq!(m.read_u8(0x10_37ff), 0);
        assert_eq!(m.read_u8(0x10_3800), 0xa5);
        assert!(!m.is_mapped(0x10_1000));
        // Released pages are reused, zeroed.
        m.write_u8(0x50_0000, 1);
        m.write_u8(0x60_0000, 1);
        assert_eq!(m.num_pages(), 5);
        assert_eq!(m.read_u64(0x50_0008), 0);
        assert_eq!(m.store.len(), 5);
        // A huge range only visits mapped pages.
        m.unmap_range(0, 1 << 47);
        assert_eq!(m.num_pages(), 0);
        assert_eq!(m.read_u8(0x10_3800), 0);
    }
    /// The accessors' fast path compares TLB tags with bare page numbers;
    /// speculative mode marks every tag so that it misses and the store
    /// overlay applies, and leaving it (or taking the overlay out) clears
    /// the marks so the fast path hits again.
    #[test]
    fn speculative_mode_bypasses_the_tlb_fast_path() {
        let mut m = GuestMemory::new();
        m.write_u64(0x4000, 0x1111);
        m.write_u64(0x5000, 0x2222);
        assert_eq!(m.read_u64(0x4000), 0x1111); // TLB filled
        let tags = |m: &GuestMemory| m.tlb_tag.iter().copied().filter(|&t| t != u64::MAX).collect::<Vec<_>>();
        assert_eq!(tags(&m), vec![4, 5]);
        m.spec_begin();
        assert_eq!(tags(&m), vec![4 | SPEC_TAG, 5 | SPEC_TAG]);
        m.write_u64(0x4000, 0x3333);
        m.write_u32(0x5004, 0x4444);
        assert_eq!(m.read_u64(0x4000), 0x3333, "the overlay wins over a cached page");
        assert_eq!(m.read_u64(0x5000), 0x4444_0000_2222);
        assert_eq!(m.peek_u8(0x4000), 0x11, "the memory itself is unchanged");
        // A page first touched on the wrong path is cached in speculative form.
        m.write_u8(0x6000, 9);
        assert!(m.has_fault(), "a wrong-path write to a new page faults");
        m.take_fault();
        assert_eq!(m.read_u8(0x6000), 0);
        // The overlay follows its thread out and back in.
        let sp = m.spec_take();
        assert!(!m.in_spec() && tags(&m).iter().all(|&t| t & SPEC_TAG == 0));
        assert_eq!(m.read_u64(0x4000), 0x1111);
        m.write_u64(0x5008, 0x5555); // another thread's real store
        m.spec_put(sp);
        assert!(tags(&m).iter().all(|&t| t & SPEC_TAG != 0));
        assert_eq!(m.read_u64(0x4000), 0x3333);
        assert_eq!(m.read_u64(0x5008), 0x5555);
        // Unmapping drops a speculative-form entry too.
        m.unmap_range(0x5000, PAGE_SIZE as u64);
        assert!(!tags(&m).contains(&(5 | SPEC_TAG)));
        m.spec_end(|_, _| {});
        assert!(tags(&m).iter().all(|&t| t & SPEC_TAG == 0));
        assert_eq!((m.read_u64(0x4000), m.read_u64(0x5000)), (0x1111, 0));
        m.write_u64(0x4000, 0x6666);
        assert_eq!(m.peek_u8(0x4000), 0x66, "writes reach the memory again");
    }
}
