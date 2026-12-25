//! The predictor extension point: the traits a direction or indirect-target
//! predictor implements, the history the branch unit keeps for them, and
//! small helpers (saturating counters, folded histories, PC hashing).
//!
//! A predictor lives in one file under `bpred/` and is made selectable by
//! one line in the registry at the end of `bpred/mod.rs`; see the guide
//! page "Extending simpipe" for a worked example.

use crate::types::{Addr, BranchInfo, BranchKind};

use super::BpredConfig;

/// 32-bit words of per-prediction metadata (sums, flags, wide indices).
pub const META_WORDS: usize = 20;
/// 16-bit slots of per-prediction metadata (tags, table indices of up to
/// 16 bits).
pub const META_HALVES: usize = 32;

/// Per-prediction scratch a predictor fills in [`DirPredictor::predict`] /
/// [`IndirectPredictor::predict`] and gets back, unchanged, in `train`. With
/// `bpred.update_at = commit` training happens when the branch commits, so
/// recomputing indices then would use a newer history; record them here.
/// It travels with every in-flight branch, so it is kept small.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredMeta {
    pub w: [u32; META_WORDS],
    pub h: [u16; META_HALVES],
}

impl Default for PredMeta {
    #[inline]
    fn default() -> Self {
        PredMeta { w: [0; META_WORDS], h: [0; META_HALVES] }
    }
}

/// Branch history the branch unit maintains for every predictor. It holds
/// the outcomes of conditional branches (actual outcomes on the correct
/// path, predicted ones on a wrong path) and a path history of taken
/// branch targets; it is saved and restored around wrong paths by the
/// branch unit itself.
#[derive(Clone)]
pub struct History {
    /// Long global direction history (newest outcome at age 0).
    pub long: GHist,
    /// The newest 64 outcomes as a shift register (bit 0 = newest).
    pub ghr: u64,
    /// Path history: two bits per taken branch target (16 bits).
    pub path: u64,
}

/// A conditional-branch direction predictor.
///
/// Every method is called by the branch unit:
/// - `predict` at fetch, for conditional branches only; it must not change
///   state (it also serves wrong-path fetch, which never trains);
/// - `train` once per correct-path prediction, at fetch or at commit
///   (`bpred.update_at`), with the outcome and the metadata `predict` wrote;
/// - `update_history` after every conditional branch is predicted, with the
///   direction fetch follows, for predictor-private speculative history;
/// - `checkpoint` / `restore` around a wrong path: `restore` must put every
///   piece of state `update_history` changes back exactly.
pub trait DirPredictor: Send + DirClone {
    /// Predict the direction of the conditional branch at `pc`. `info`
    /// carries the decoded target; oracle predictors may also read the
    /// actual outcome `info.taken`.
    fn predict(&self, h: &History, pc: Addr, info: &BranchInfo, meta: &mut PredMeta) -> bool;
    /// Learn the outcome of a prediction.
    fn train(&mut self, pc: Addr, taken: bool, meta: &PredMeta);
    /// A conditional branch at `pc` was predicted and fetch follows `taken`
    /// (called after `h` has been updated with it).
    fn update_history(&mut self, _h: &History, _pc: Addr, _taken: bool) {}
    /// Save the speculative state changed by `update_history`.
    fn checkpoint(&mut self) {}
    /// Put back the state saved by the last `checkpoint`.
    fn restore(&mut self) {}
    /// Copy the state `update_history` changes into history slot `slot`
    /// (simultaneous threads with their own histories keep one slot per
    /// thread and one per thread's wrong-path checkpoint). The branch unit
    /// first saves every slot it will use, before any prediction.
    fn save_history(&mut self, _slot: usize) {}
    /// Make the state saved in `slot` the current one.
    fn load_history(&mut self, _slot: usize) {}
}

/// An indirect-branch target predictor (indirect jumps and calls; returns
/// use the return address stack). Same calling conventions as
/// [`DirPredictor`]; a `None` prediction falls back to the BTB.
pub trait IndirectPredictor: Send + IndClone {
    fn predict(&self, h: &History, pc: Addr, meta: &mut PredMeta) -> Option<Addr>;
    fn train(&mut self, pc: Addr, target: Addr, meta: &PredMeta);
    /// Every control-flow micro-op fetch follows: its kind, direction and
    /// next fetch address (called after `h` has been updated with it).
    fn update_history(&mut self, _h: &History, _pc: Addr, _kind: BranchKind, _taken: bool, _next: Addr) {}
    fn checkpoint(&mut self) {}
    fn restore(&mut self) {}
    /// See [`DirPredictor::save_history`].
    fn save_history(&mut self, _slot: usize) {}
    /// See [`DirPredictor::load_history`].
    fn load_history(&mut self, _slot: usize) {}
}

/// Cloning of boxed predictors; implemented for every `Clone` predictor.
pub trait DirClone {
    fn clone_box(&self) -> Box<dyn DirPredictor>;
}
impl<T: DirPredictor + Clone + 'static> DirClone for T {
    fn clone_box(&self) -> Box<dyn DirPredictor> {
        Box::new(self.clone())
    }
}

/// Cloning of boxed indirect predictors.
pub trait IndClone {
    fn clone_box(&self) -> Box<dyn IndirectPredictor>;
}
impl<T: IndirectPredictor + Clone + 'static> IndClone for T {
    fn clone_box(&self) -> Box<dyn IndirectPredictor> {
        Box::new(self.clone())
    }
}

/// One registered predictor: its configuration name, display label and
/// constructor.
pub struct Registration<P: ?Sized> {
    pub name: &'static str,
    pub label: &'static str,
    pub build: fn(&BpredConfig) -> Box<P>,
}

// ------------------------------------------------------------------ helpers

/// Copy `v` into history slot `slot` of `slots` (see
/// [`DirPredictor::save_history`]), growing the slots as needed.
#[inline]
pub fn slot_save<T: Clone>(slots: &mut Vec<T>, slot: usize, v: &T) {
    if slots.len() <= slot {
        slots.resize(slot + 1, v.clone());
    }
    slots[slot].clone_from(v);
}

/// Copy history slot `slot` into `v` (unchanged if the slot was never saved).
#[inline]
pub fn slot_load<T: Clone>(slots: &[T], slot: usize, v: &mut T) {
    if let Some(s) = slots.get(slot) {
        v.clone_from(s);
    }
}

/// Saturating up/down counter in `0..=max`.
#[inline]
pub fn ctr_update(c: &mut u8, taken: bool, max: u8) {
    if taken {
        if *c < max {
            *c += 1;
        }
    } else if *c > 0 {
        *c -= 1;
    }
}

/// Saturating signed counter in `lo..=hi`.
#[inline]
pub fn sctr_update(c: &mut i8, up: bool, lo: i8, hi: i8) {
    if up {
        if *c < hi {
            *c += 1;
        }
    } else if *c > lo {
        *c -= 1;
    }
}

/// Direct-mapped table index of a branch PC. Instructions are at least 2
/// bytes apart, so bit 0 is dropped; the bits above the index are folded in
/// so code aligned to 4 bytes (RISC-V without C, x86 jump targets) still
/// uses every entry.
#[inline]
pub fn pc_index(pc: Addr, bits: u32) -> usize {
    let p = pc >> 1;
    ((p ^ (p >> bits)) as usize) & ((1usize << bits) - 1)
}

/// XOR-fold `h` into `bits` bits.
#[inline]
pub fn fold(mut h: u64, bits: u32) -> u64 {
    let mut out = 0u64;
    while h != 0 {
        out ^= h & ((1u64 << bits) - 1);
        h >>= bits;
    }
    out
}

/// Geometric series of `n` history lengths from `min` to `max`.
pub fn geometric(n: usize, min: f64, max: f64) -> Vec<usize> {
    (0..n)
        .map(
            |i| {
                if n == 1 {
                    max as usize
                } else {
                    (min * (max / min).powf(i as f64 / (n - 1) as f64)).round() as usize
                }
            },
        )
        .collect()
}

/// Long history as a ring of bits.
#[derive(Clone)]
pub struct GHist {
    bits: Vec<u64>,
    len: usize,
    head: usize, // index of newest bit
}

impl GHist {
    /// A history keeping at least `len` bits (rounded up to 64).
    pub fn new(len: usize) -> Self {
        let len = len.max(64);
        GHist { bits: vec![0; len.div_ceil(64)], len: len.div_ceil(64) * 64, head: 0 }
    }
    #[inline]
    pub fn push(&mut self, taken: bool) {
        self.head += 1;
        if self.head == self.len {
            self.head = 0;
        }
        let (w, b) = (self.head / 64, self.head % 64);
        if taken {
            self.bits[w] |= 1 << b;
        } else {
            self.bits[w] &= !(1 << b);
        }
    }
    /// The bit pushed `age` pushes ago (0 = newest).
    #[inline]
    pub fn get(&self, age: usize) -> u64 {
        // `age <= len` (callers ask for ages within the capacity).
        let i = if age <= self.head { self.head - age } else { self.head + self.len - age };
        (self.bits[i / 64] >> (i % 64)) & 1
    }
    /// Bits kept.
    pub fn capacity(&self) -> usize {
        self.len
    }
}

/// Incrementally maintained folded history (a circular shift register
/// holding the XOR-fold of the newest `orig_len` history bits).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Folded {
    pub comp: u64,
    orig_len: usize,
    comp_len: u32,
    outpoint: u32,
}

impl Folded {
    pub fn new(orig_len: usize, comp_len: u32) -> Self {
        Folded { comp: 0, orig_len, comp_len, outpoint: (orig_len as u32) % comp_len }
    }
    /// Call after the newest bit was pushed into `h`.
    #[inline]
    pub fn update(&mut self, h: &GHist) {
        self.update_bits(h.get(0), h.get(self.orig_len));
    }
    /// History length folded.
    #[inline]
    pub fn orig_len(&self) -> usize {
        self.orig_len
    }
    /// [`Folded::update`] with the newest bit and the bit leaving the
    /// window (`orig_len` pushes ago) already read.
    #[inline]
    pub fn update_bits(&mut self, newb: u64, oldb: u64) {
        self.comp = (self.comp << 1) | newb;
        self.comp ^= oldb << self.outpoint;
        self.comp ^= self.comp >> self.comp_len;
        self.comp &= (1u64 << self.comp_len) - 1;
    }
}

/// Small deterministic xorshift generator for allocation decisions.
#[inline]
pub fn xorshift32(s: &mut u32) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s
}
