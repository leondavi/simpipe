//! Branch prediction: pluggable direction predictors (static, bimodal,
//! gshare, tournament, TAGE, TAGE-SC-L, hashed perceptron, perfect),
//! pluggable indirect-target predictors (a path-hashed table, ITTAGE), a
//! set-associative BTB with an optional level-0 BTB and a return address
//! stack.
//!
//! The frontend model asks [`BranchUnit::predict`] for every control
//! micro-op at fetch time with the *actual* outcome known
//! (functional-first), and receives the resulting [`Outcome`]: correct,
//! a cheap decode-time redirect (BTB miss on a direct branch) or a full
//! misprediction resolved at execute.
//!
//! The tables are trained either at prediction time (`update_at = fetch`)
//! or when the branch commits (`update_at = commit`). In the latter case
//! the metadata a prediction recorded (table indices, tags) travels with
//! the branch, so the update uses the history the prediction saw, as
//! hardware does. Histories are always updated at prediction time (the
//! stream is the correct path, so speculative history is exact); around a
//! wrong path they are saved and restored (see [`BranchUnit::checkpoint`]).
//!
//! Direction and indirect predictors implement the traits in [`api`] and
//! are listed in the registry at the end of this file: adding a predictor
//! takes one new file in this directory and one registration line.

pub mod api;

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::{Addr, BranchInfo, BranchKind};
use api::{DirPredictor, GHist, History, IndirectPredictor, PredMeta, Registration};

/// A registered predictor name, as it appears in the configuration
/// (`bpred.kind = "tage"`): serialized as the name, deserialized by
/// looking it up in the registry.
macro_rules! registered_name {
    ($(#[$m:meta])* $t:ident, $list:ident, $what:literal) => {
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $t(&'static str);

        impl $t {
            /// Configuration name.
            pub fn name(self) -> &'static str {
                self.0
            }
            /// Short display label.
            pub fn label(self) -> &'static str {
                $list.iter().find(|r| r.name == self.0).map(|r| r.label).unwrap_or(self.0)
            }
            /// The registered predictor called `name`.
            pub fn from_name(name: &str) -> Option<Self> {
                $list.iter().find(|r| r.name == name).map(|r| $t(r.name))
            }
            /// Every registered predictor, in registry order.
            pub fn all() -> impl Iterator<Item = Self> {
                $list.iter().map(|r| $t(r.name))
            }
            /// Comma-separated registered names (for error messages).
            pub fn names() -> String {
                $list.iter().map(|r| r.name).collect::<Vec<_>>().join(", ")
            }
        }

        impl fmt::Debug for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.0)
            }
        }

        impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.0)
            }
        }

        impl Serialize for $t {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.0)
            }
        }

        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = String::deserialize(d)?;
                $t::from_name(&s).ok_or_else(|| {
                    serde::de::Error::custom(format!(
                        concat!("unknown ", $what, " `{}` (registered: {})"),
                        s,
                        $t::names()
                    ))
                })
            }
        }
    };
}

registered_name!(
    /// Direction predictor, by registered name (`bpred.kind`).
    DirKind,
    DIRECTION_PREDICTORS,
    "branch direction predictor"
);

registered_name!(
    /// Indirect-target predictor, by registered name (`bpred.indirect_kind`).
    IndirectKind,
    INDIRECT_PREDICTORS,
    "indirect target predictor"
);

#[allow(non_upper_case_globals)]
impl DirKind {
    /// Always predict not-taken.
    pub const StaticNotTaken: DirKind = DirKind("static_not_taken");
    /// Backward taken, forward not taken.
    pub const StaticBtfn: DirKind = DirKind("static_btfn");
    pub const Bimodal: DirKind = DirKind("bimodal");
    pub const Gshare: DirKind = DirKind("gshare");
    /// Local/global tournament.
    pub const Tournament: DirKind = DirKind("tournament");
    /// TAGE (tagged geometric history lengths).
    pub const Tage: DirKind = DirKind("tage");
    /// Oracle direction (upper bound studies).
    pub const Perfect: DirKind = DirKind("perfect");
    /// TAGE with a loop predictor and a statistical corrector.
    pub const TageScL: DirKind = DirKind("tage_sc_l");
    /// Hashed perceptron.
    pub const Perceptron: DirKind = DirKind("perceptron");
}

#[allow(non_upper_case_globals)]
impl IndirectKind {
    /// One table indexed by PC and path history.
    pub const Table: IndirectKind = IndirectKind("table");
    /// ITTAGE-style tagged tables with geometric history lengths.
    pub const Ittage: IndirectKind = IndirectKind("ittage");
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BpredConfig {
    pub kind: DirKind,
    /// log2 of pattern-history-table entries (bimodal/gshare/tournament/TAGE base).
    pub table_bits: u32,
    /// Global history length in bits (gshare/tournament).
    pub history_bits: u32,
    pub btb_entries: u32,
    pub btb_assoc: u32,
    /// Entries of a small fully associative level-0 BTB holding the most
    /// recent taken branches. Its hits redirect fetch with no bubble.
    pub btb_l0_entries: u32,
    /// Fetch bubble cycles after a correctly predicted taken branch whose
    /// target comes from the main BTB (a level-0 miss). 0 = every BTB hit
    /// is bubble-free.
    pub btb_bubble: u32,
    pub ras_entries: u32,
    /// log2 of indirect-target predictor entries (the ITTAGE base table).
    pub indirect_bits: u32,
    /// TAGE: number of tagged tables and their log2 sizes.
    pub tage_tables: u32,
    pub tage_table_bits: u32,
    /// TAGE: mean tag width; the tags of the shortest-history table are
    /// `tage_tag_spread` bits narrower and those of the longest-history
    /// table as much wider, growing linearly in between (each within 4..=16).
    pub tage_tag_bits: u32,
    pub tage_tag_spread: u32,
    pub tage_max_history: u32,
    /// When the direction and indirect-target tables are trained.
    pub update_at: UpdateAt,
    /// Perceptron: weight tables besides the bias table (a third over the
    /// newest history bits, the rest one per history segment).
    pub perceptron_tables: u32,
    /// Perceptron: log2 weights per table.
    pub perceptron_table_bits: u32,
    /// Perceptron: global history bits split between the segment tables.
    pub perceptron_history: u32,
    /// TAGE-SC-L: log2 loop-predictor entries.
    pub loop_bits: u32,
    /// TAGE-SC-L: statistical-corrector tables (the bias table included).
    pub sc_tables: u32,
    /// TAGE-SC-L: log2 counters per statistical-corrector table.
    pub sc_table_bits: u32,
    /// Indirect-target predictor.
    pub indirect_kind: IndirectKind,
    /// ITTAGE: tagged tables, their log2 sizes, tag width and longest history.
    pub ittage_tables: u32,
    pub ittage_table_bits: u32,
    pub ittage_tag_bits: u32,
    pub ittage_max_history: u32,
}

/// When the predictor tables learn a branch's outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateAt {
    /// Immediately at prediction (an idealisation: younger in-flight
    /// branches already see the outcome).
    Fetch,
    /// When the branch commits (in-order cores: when it resolves).
    Commit,
}

impl Default for BpredConfig {
    fn default() -> Self {
        BpredConfig {
            kind: DirKind::Tage,
            table_bits: 13,
            history_bits: 16,
            btb_entries: 4096,
            btb_assoc: 4,
            btb_l0_entries: 0,
            btb_bubble: 0,
            ras_entries: 32,
            indirect_bits: 10,
            tage_tables: 7,
            tage_table_bits: 10,
            // Tags of 7 to 13 bits: 15.1 KiB with the 8K-entry base table.
            tage_tag_bits: 10,
            tage_tag_spread: 3,
            // Histories of 4, 8, 16, ... 256 branches: a loop body of two
            // branches is learnt up to 128 iterations.
            tage_max_history: 256,
            // Hardware trains at retirement (or resolution); the delay costs
            // up to ~1% more mispredictions on the bundled benchmarks.
            update_at: UpdateAt::Commit,
            perceptron_tables: 24,
            perceptron_table_bits: 11,
            perceptron_history: 96,
            loop_bits: 6,
            sc_tables: 5,
            sc_table_bits: 10,
            indirect_kind: IndirectKind::Table,
            ittage_tables: 6,
            ittage_table_bits: 9,
            ittage_tag_bits: 11,
            ittage_max_history: 128,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Correct,
    /// Direction right (or unconditional) but target unknown at fetch;
    /// redirected once the instruction is decoded.
    DecodeRedirect,
    /// Resolved at execute; pipeline must be refilled.
    Mispredict,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct BpredStats {
    pub branches: u64,
    pub cond_branches: u64,
    pub cond_mispredicts: u64,
    pub indirect: u64,
    pub indirect_mispredicts: u64,
    pub returns: u64,
    pub return_mispredicts: u64,
    pub btb_misses: u64,
    pub decode_redirects: u64,
    pub mispredicts: u64,
    /// Correctly predicted taken branches that paid the main-BTB bubble.
    #[serde(default)]
    pub btb_bubbles: u64,
}

impl BpredStats {
    pub fn accuracy(&self) -> f64 {
        if self.branches == 0 {
            1.0
        } else {
            1.0 - self.mispredicts as f64 / self.branches as f64
        }
    }
}

// ---------------------------------------------------------------- the unit
#[derive(Clone)]
struct BtbEntry {
    tag: Addr,
    target: Addr,
    lru: u32,
}

/// Which predictor a pending update trains.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MetaKind {
    None,
    Dir,
    Ind,
}

/// A predicted branch whose table update is still due.
#[derive(Clone, Copy)]
struct Pending {
    pc: Addr,
    taken: bool,
    target: Addr,
    kind: MetaKind,
    meta: PredMeta,
}

/// FIFO of pending updates whose slots are reused without being cleared:
/// a prediction writes its metadata straight into its slot, and a
/// predictor only reads the metadata it wrote.
#[derive(Clone, Default)]
struct PendingQueue {
    buf: Vec<Pending>,
    head: usize,
    len: usize,
}

impl PendingQueue {
    /// Append a slot holding stale data and return it.
    #[inline]
    fn push_slot(&mut self) -> &mut Pending {
        if self.len == self.buf.len() {
            // Grow, keeping the entries in order from index 0.
            let empty = Pending { pc: 0, taken: false, target: 0, kind: MetaKind::None, meta: PredMeta::default() };
            let mut v = Vec::with_capacity((self.buf.len() * 2).max(16));
            v.extend((0..self.len).map(|i| self.buf[(self.head + i) % self.buf.len()]));
            v.resize(v.capacity(), empty);
            self.buf = v;
            self.head = 0;
        }
        let i = (self.head + self.len) % self.buf.len();
        self.len += 1;
        &mut self.buf[i]
    }
    #[inline]
    fn pop_front(&mut self) -> Option<&Pending> {
        if self.len == 0 {
            return None;
        }
        let i = self.head;
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Some(&self.buf[i])
    }
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Per-hardware-thread return address stack.
#[derive(Clone)]
struct Ras {
    stack: Vec<Addr>,
    top: usize,
    count: usize,
}

impl Ras {
    fn new(n: usize) -> Self {
        Ras { stack: vec![0; n.max(1)], top: 0, count: 0 }
    }
    fn push(&mut self, ret: Addr) {
        self.top = (self.top + 1) % self.stack.len();
        self.stack[self.top] = ret;
        self.count = (self.count + 1).min(self.stack.len());
    }
    fn pop(&mut self) -> Option<Addr> {
        if self.count == 0 {
            return None;
        }
        let r = self.stack[self.top];
        self.top = (self.top + self.stack.len() - 1) % self.stack.len();
        self.count -= 1;
        Some(r)
    }
}

/// What the frontend experiences for one control micro-op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prediction {
    pub outcome: Outcome,
    /// Fetch bubble cycles after a correctly predicted taken branch (the
    /// target came from a slower BTB level).
    pub bubble: u32,
    /// The fetch address the front end follows after this micro-op: the
    /// actual next PC unless `outcome` is a misprediction, in which case it
    /// is the start of the wrong path.
    pub next_pc: Addr,
}

/// Speculative state saved at a mispredicted branch and put back when its
/// wrong path is squashed (see [`BranchUnit::checkpoint`]); the
/// predictors save their own private state.
#[derive(Clone)]
struct SpecState {
    tid: usize,
    hist: History,
    ras: Ras,
}

pub struct BranchUnit {
    pub cfg: BpredConfig,
    hist: History,
    dir: Box<dyn DirPredictor>,
    ind: Box<dyn IndirectPredictor>,
    btb: Vec<BtbEntry>,
    btb_sets: usize,
    btb_ways: usize,
    btb_clock: u32,
    /// Level-0 BTB: (branch PC, last use), most recent taken branches.
    l0: Vec<(Addr, u32)>,
    /// Open-addressing index of `l0` by branch PC: `i + 1` for entry `i`,
    /// 0 for an empty slot (a power-of-two table at most half full).
    l0_index: Vec<u32>,
    ras: Vec<Ras>,
    /// Updates waiting for their branch to commit, per hardware thread.
    pending: Vec<PendingQueue>,
    /// The update of a prediction trained at once (`update_at = fetch`).
    scratch: Pending,
    /// State saved by `checkpoint`, valid while a wrong path is fetched.
    spec: Option<Box<SpecState>>,
    /// Simultaneous threads (see [`BranchUnit::set_threads`]).
    smt: Option<Box<SmtHistories>>,
    pub stats: BpredStats,
}

/// Histories of the simultaneous threads of an out-of-order core. The
/// tables are shared; with `per_thread` each thread also has its own
/// global, path and predictor-private histories: the live state of the
/// `active` thread is the branch unit's own, the others wait in their
/// slots (slot `t`), and slot `n + t` holds thread `t`'s wrong-path
/// checkpoint. Without it one history interleaves every thread's outcomes,
/// and wrong-path fetch reads it without changing it (repairing it would
/// also undo the other threads' updates).
#[derive(Clone)]
struct SmtHistories {
    n: usize,
    per_thread: bool,
    active: usize,
    hist: Vec<History>,
    /// Return stacks saved at each thread's wrong-path checkpoint.
    ras: Vec<Ras>,
}

impl Clone for BranchUnit {
    fn clone(&self) -> Self {
        BranchUnit {
            cfg: self.cfg.clone(),
            hist: self.hist.clone(),
            dir: self.dir.clone_box(),
            ind: self.ind.clone_box(),
            btb: self.btb.clone(),
            btb_sets: self.btb_sets,
            btb_ways: self.btb_ways,
            btb_clock: self.btb_clock,
            l0: self.l0.clone(),
            l0_index: self.l0_index.clone(),
            ras: self.ras.clone(),
            pending: self.pending.clone(),
            scratch: self.scratch,
            spec: self.spec.clone(),
            smt: self.smt.clone(),
            stats: self.stats.clone(),
        }
    }
}

/// Build the direction predictor registered as `kind`.
pub fn build_direction(cfg: &BpredConfig) -> Box<dyn DirPredictor> {
    let r = DIRECTION_PREDICTORS.iter().find(|r| r.name == cfg.kind.name()).expect("registered predictor");
    (r.build)(cfg)
}

/// Build the indirect-target predictor registered as `indirect_kind`.
pub fn build_indirect(cfg: &BpredConfig) -> Box<dyn IndirectPredictor> {
    let r = INDIRECT_PREDICTORS.iter().find(|r| r.name == cfg.indirect_kind.name()).expect("registered predictor");
    (r.build)(cfg)
}

impl BranchUnit {
    pub fn new(cfg: BpredConfig) -> Self {
        let ways = cfg.btb_assoc.max(1) as usize;
        let sets = ((cfg.btb_entries.max(1) as usize) / ways).max(1).next_power_of_two();
        let hist_len = cfg.tage_max_history.max(cfg.history_bits) as usize + 64;
        BranchUnit {
            hist: History { long: GHist::new(hist_len), ghr: 0, path: 0 },
            dir: build_direction(&cfg),
            ind: build_indirect(&cfg),
            btb: vec![BtbEntry { tag: Addr::MAX, target: 0, lru: 0 }; sets * ways],
            btb_sets: sets,
            btb_ways: ways,
            btb_clock: 0,
            l0: Vec::with_capacity(cfg.btb_l0_entries as usize),
            l0_index: vec![0; (cfg.btb_l0_entries as usize * 2).next_power_of_two().max(2)],
            ras: vec![Ras::new(cfg.ras_entries as usize)],
            pending: Vec::new(),
            scratch: Pending { pc: 0, taken: false, target: 0, kind: MetaKind::None, meta: PredMeta::default() },
            spec: None,
            smt: None,
            stats: BpredStats::default(),
            cfg,
        }
    }

    /// Serve `n` simultaneous hardware threads (an out-of-order core with
    /// `ooo.threads = n`), with their own branch histories when
    /// `per_thread_history` (see [`SmtHistories`]). Call it before the
    /// first prediction. One thread needs nothing.
    pub fn set_threads(&mut self, n: usize, per_thread_history: bool) {
        if n <= 1 {
            self.smt = None;
            return;
        }
        let ras = Ras::new(self.cfg.ras_entries as usize);
        if self.ras.len() < n {
            self.ras.resize(n, ras.clone());
        }
        let mut hist = Vec::new();
        if per_thread_history {
            // Every thread and every checkpoint starts from the empty history.
            hist = vec![self.hist.clone(); 2 * n];
            for slot in 0..2 * n {
                self.dir.save_history(slot);
                self.ind.save_history(slot);
            }
        }
        self.smt =
            Some(Box::new(SmtHistories { n, per_thread: per_thread_history, active: 0, hist, ras: vec![ras; n] }));
    }

    /// Make thread `tid`'s histories the live ones (per-thread histories).
    #[inline]
    fn select(&mut self, tid: usize) {
        if let Some(s) = self.smt.as_deref() {
            if s.per_thread && s.active != tid {
                self.switch_history(tid, tid);
            }
        }
    }

    /// Park the active thread's histories in its slot and load `slot` as
    /// the live histories of thread `tid`.
    #[cold]
    #[inline(never)]
    fn switch_history(&mut self, tid: usize, slot: usize) {
        let Some(s) = self.smt.as_deref_mut() else { return };
        let a = s.active;
        if a < s.n && a != tid {
            s.hist[a].clone_from(&self.hist);
            self.dir.save_history(a);
            self.ind.save_history(a);
        }
        if let Some(h) = s.hist.get(slot) {
            self.hist.clone_from(h);
            self.dir.load_history(slot);
            self.ind.load_history(slot);
        }
        s.active = tid;
    }

    #[inline]
    fn train(dir: &mut dyn DirPredictor, ind: &mut dyn IndirectPredictor, p: &Pending) {
        match p.kind {
            MetaKind::None => {}
            MetaKind::Dir => dir.train(p.pc, p.taken, &p.meta),
            MetaKind::Ind => ind.train(p.pc, p.target, &p.meta),
        }
    }

    /// BTB set of a branch. The PC bits above the set index are folded in so
    /// code aligned to 4 bytes (RISC-V without C) still uses every set.
    #[inline]
    fn btb_set(&self, pc: Addr) -> usize {
        let p = pc >> 1;
        ((p ^ (p >> self.btb_sets.trailing_zeros())) as usize) & (self.btb_sets - 1)
    }

    fn btb_lookup(&mut self, pc: Addr) -> Option<Addr> {
        let set = self.btb_set(pc);
        let base = set * self.btb_ways;
        self.btb_clock = self.btb_clock.wrapping_add(1);
        for i in base..base + self.btb_ways {
            if self.btb[i].tag == pc {
                self.btb[i].lru = self.btb_clock;
                return Some(self.btb[i].target);
            }
        }
        None
    }

    fn btb_insert(&mut self, pc: Addr, target: Addr) {
        let set = self.btb_set(pc);
        let base = set * self.btb_ways;
        let clock = self.btb_clock;
        let victim = (base..base + self.btb_ways).find(|&i| self.btb[i].tag == pc).unwrap_or_else(|| {
            (base..base + self.btb_ways).max_by_key(|&i| clock.wrapping_sub(self.btb[i].lru)).unwrap()
        });
        self.btb[victim] = BtbEntry { tag: pc, target, lru: clock };
    }

    /// Home slot of branch `pc` in `l0_index`.
    #[inline]
    fn l0_home(&self, pc: Addr) -> usize {
        let h = (pc >> 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> 40) as usize & (self.l0_index.len() - 1)
    }

    /// The `l0_index` slot holding branch `pc`, or the empty slot that ends
    /// its probe sequence.
    #[inline]
    fn l0_find(&self, pc: Addr) -> usize {
        let m = self.l0_index.len() - 1;
        let mut i = self.l0_home(pc);
        loop {
            let e = self.l0_index[i];
            if e == 0 || self.l0[e as usize - 1].0 == pc {
                return i;
            }
            i = (i + 1) & m;
        }
    }

    /// Remove the `l0_index` slot `i` (backward-shift deletion keeps every
    /// remaining entry reachable from its home slot).
    fn l0_unindex(&mut self, mut i: usize) {
        let m = self.l0_index.len() - 1;
        let mut j = i;
        loop {
            j = (j + 1) & m;
            let e = self.l0_index[j];
            if e == 0 {
                break;
            }
            let home = self.l0_home(self.l0[e as usize - 1].0);
            // Move entry `j` into the hole unless its home lies cyclically in (i, j].
            if (j.wrapping_sub(home) & m) >= (j.wrapping_sub(i) & m) {
                self.l0_index[i] = e;
                i = j;
            }
        }
        self.l0_index[i] = 0;
    }

    /// Look up and update the level-0 BTB for a taken branch; true on a
    /// hit. The table is fully associative with LRU replacement; the PC
    /// index finds an entry without scanning the table.
    fn l0_access(&mut self, pc: Addr) -> bool {
        let cap = self.cfg.btb_l0_entries as usize;
        if cap == 0 {
            return false;
        }
        let clock = self.btb_clock;
        let slot = self.l0_find(pc);
        let e = self.l0_index[slot];
        if e != 0 {
            self.l0[e as usize - 1].1 = clock;
            return true;
        }
        if self.l0.len() < cap {
            self.l0.push((pc, clock));
            self.l0_index[slot] = self.l0.len() as u32;
        } else {
            let v = (0..self.l0.len()).max_by_key(|&i| clock.wrapping_sub(self.l0[i].1)).unwrap();
            let old = self.l0_find(self.l0[v].0);
            self.l0_unindex(old);
            self.l0[v] = (pc, clock);
            let slot = self.l0_find(pc);
            self.l0_index[slot] = v as u32 + 1;
        }
        false
    }

    /// Predict a control-flow micro-op of hardware thread `tid` at fetch.
    /// `ret` is the return address a call pushes. The tables are trained at
    /// once or, with `update_at = commit`, by [`BranchUnit::commit`].
    pub fn predict(&mut self, tid: usize, pc: Addr, ret: Addr, info: &BranchInfo) -> Prediction {
        let defer = self.cfg.update_at == UpdateAt::Commit;
        self.predict_inner(tid, pc, ret, info, defer)
    }

    /// Train the update a prediction of thread `tid` left pending, when the
    /// branch at `pc` commits. A no-op unless `update_at = commit`.
    #[inline]
    pub fn commit(&mut self, tid: usize, pc: Addr) {
        let Some(q) = self.pending.get_mut(tid) else { return };
        // Pending updates are in program order; entries that never commit
        // (a stream cut short by a limit) are dropped when the queue resyncs.
        while let Some(p) = q.pop_front() {
            if p.pc == pc {
                Self::train(self.dir.as_mut(), self.ind.as_mut(), p);
                return;
            }
        }
    }

    /// Predict and immediately train (functional warming, tests).
    pub fn predict_and_train(&mut self, pc: Addr, info: &BranchInfo) -> Outcome {
        self.predict_inner(0, pc, pc.wrapping_add(4), info, false).outcome
    }

    /// Functional warming of thread `tid`: predict and train at once.
    pub fn warm(&mut self, tid: usize, pc: Addr, ret: Addr, info: &BranchInfo) {
        self.predict_inner(tid, pc, ret, info, false);
    }

    /// Record that fetch follows `taken` / `next` after the control micro-op
    /// at `pc`: global and path histories, then the predictors' own.
    #[inline]
    fn update_histories(&mut self, pc: Addr, kind: BranchKind, taken: bool, next: Addr) {
        if kind == BranchKind::Cond {
            self.hist.long.push(taken);
            self.hist.ghr = (self.hist.ghr << 1) | taken as u64;
            self.dir.update_history(&self.hist, pc, taken);
        }
        if taken {
            self.hist.path = (self.hist.path << 2) ^ (next >> 2);
            self.hist.path &= 0xffff;
        }
        self.ind.update_history(&self.hist, pc, kind, taken, next);
    }

    fn predict_inner(&mut self, tid: usize, pc: Addr, ret: Addr, info: &BranchInfo, defer: bool) -> Prediction {
        self.select(tid);
        self.stats.branches += 1;
        if tid >= self.ras.len() {
            self.ras.resize(tid + 1, Ras::new(self.cfg.ras_entries as usize));
        }
        let btb = self.btb_lookup(pc);
        // The update is recorded in place: in the commit queue, or in the
        // scratch slot when it is trained at once.
        let pend = if defer {
            if tid >= self.pending.len() {
                self.pending.resize_with(tid + 1, Default::default);
            }
            self.pending[tid].push_slot()
        } else {
            &mut self.scratch
        };
        pend.pc = pc;
        pend.taken = info.taken;
        pend.target = info.target;
        pend.kind = MetaKind::None;
        // `ret` is the fall-through address (what a call pushes).
        let actual_next = if info.taken { info.target } else { ret };
        let mut wrong_next = actual_next;
        let outcome = match info.kind {
            BranchKind::Cond => {
                self.stats.cond_branches += 1;
                let pred = self.dir.predict(&self.hist, pc, info, &mut pend.meta);
                pend.kind = MetaKind::Dir;
                // A mispredicted conditional branch goes the other way.
                wrong_next = if info.taken { ret } else { info.target };
                if btb.is_none() {
                    // Fetch does not know this is a branch and falls through.
                    // Decode identifies it: a taken prediction redirects there
                    // (direct target); a not-taken one keeps the fall-through.
                    self.stats.btb_misses += 1;
                    match (info.taken, pred) {
                        (false, _) => Outcome::Correct,
                        (true, true) => Outcome::DecodeRedirect,
                        (true, false) => {
                            self.stats.cond_mispredicts += 1;
                            Outcome::Mispredict
                        }
                    }
                } else if pred != info.taken {
                    self.stats.cond_mispredicts += 1;
                    Outcome::Mispredict
                } else {
                    Outcome::Correct
                }
            }
            BranchKind::Direct | BranchKind::Call => {
                if btb.is_none() {
                    self.stats.btb_misses += 1;
                    Outcome::DecodeRedirect
                } else {
                    Outcome::Correct
                }
            }
            BranchKind::Return | BranchKind::ReturnCall => {
                self.stats.returns += 1;
                let pred = self.ras[tid].pop().or(btb);
                wrong_next = pred.unwrap_or(ret);
                if pred == Some(info.target) {
                    Outcome::Correct
                } else {
                    self.stats.return_mispredicts += 1;
                    Outcome::Mispredict
                }
            }
            BranchKind::Indirect | BranchKind::IndirectCall => {
                self.stats.indirect += 1;
                let pred = self.ind.predict(&self.hist, pc, &mut pend.meta).or(btb);
                pend.kind = MetaKind::Ind;
                wrong_next = pred.unwrap_or(ret);
                if pred == Some(info.target) {
                    Outcome::Correct
                } else {
                    self.stats.indirect_mispredicts += 1;
                    Outcome::Mispredict
                }
            }
        };
        if !defer {
            Self::train(self.dir.as_mut(), self.ind.as_mut(), &self.scratch);
        }
        if info.kind.is_call() {
            self.ras[tid].push(ret);
        }
        let mut bubble = 0;
        if info.taken {
            // Taken branches found only in the main BTB redirect fetch a
            // few cycles late; the level-0 BTB caches the recent ones.
            let l0_hit = self.l0_access(pc);
            if outcome == Outcome::Correct && !l0_hit && self.cfg.btb_bubble > 0 {
                bubble = self.cfg.btb_bubble;
                self.stats.btb_bubbles += 1;
            }
            self.btb_insert(pc, info.target);
        }
        self.update_histories(pc, info.kind, info.taken, info.target);
        let next_pc = match outcome {
            Outcome::Mispredict => {
                self.stats.mispredicts += 1;
                wrong_next
            }
            Outcome::DecodeRedirect => {
                self.stats.decode_redirects += 1;
                actual_next
            }
            Outcome::Correct => actual_next,
        };
        Prediction { outcome, bubble, next_pc }
    }

    // ------------------------------------------------------- wrong path
    /// Save the speculative state of thread `tid` (global and path
    /// histories, return stack, the predictors' private histories) right
    /// after a branch it mispredicted, so that [`BranchUnit::restore`] can
    /// repair it when the wrong path the front end follows meanwhile is
    /// squashed. The saved histories hold the branch's actual outcome: that
    /// is the repaired state.
    pub fn checkpoint(&mut self, tid: usize) {
        if tid >= self.ras.len() {
            self.ras.resize(tid + 1, Ras::new(self.cfg.ras_entries as usize));
        }
        if self.smt.is_some() {
            self.select(tid);
            let ras = &self.ras[tid];
            let Some(s) = self.smt.as_deref_mut() else { return };
            if let Some(r) = s.ras.get_mut(tid) {
                r.clone_from(ras);
            }
            if s.per_thread {
                let slot = s.n + tid;
                s.hist[slot].clone_from(&self.hist);
                self.dir.save_history(slot);
                self.ind.save_history(slot);
            }
            return;
        }
        match self.spec.as_mut() {
            Some(s) => {
                s.tid = tid;
                s.hist.clone_from(&self.hist);
                s.ras.clone_from(&self.ras[tid]);
            }
            None => self.spec = Some(Box::new(SpecState { tid, hist: self.hist.clone(), ras: self.ras[tid].clone() })),
        }
        self.dir.checkpoint();
        self.ind.checkpoint();
    }

    /// Put back the state saved by the last [`BranchUnit::checkpoint`] of
    /// thread `tid`.
    pub fn restore(&mut self, tid: usize) {
        if let Some(s) = self.smt.as_deref() {
            if let (Some(saved), Some(r)) = (s.ras.get(tid), self.ras.get_mut(tid)) {
                r.clone_from(saved);
            }
            if s.per_thread {
                let slot = s.n + tid;
                self.switch_history(tid, slot);
            }
            return;
        }
        let Some(s) = self.spec.as_mut() else { return };
        self.hist.clone_from(&s.hist);
        self.ras[s.tid].clone_from(&s.ras);
        self.dir.restore();
        self.ind.restore();
    }

    /// Predict a control micro-op of thread `tid` on the wrong path, between
    /// a [`BranchUnit::checkpoint`] and the matching [`BranchUnit::restore`].
    /// Returns the next fetch address: the predicted target, or
    /// `fallthrough` when the branch is predicted not taken or no target is
    /// known. The tables (direction, BTB, indirect) are only read; the
    /// histories and the return stack are updated speculatively, as fetch
    /// does in hardware, and repaired by `restore`. Nothing is trained and
    /// no statistic is counted.
    pub fn predict_wrong_path(&mut self, tid: usize, pc: Addr, fallthrough: Addr, info: &BranchInfo) -> Addr {
        if tid >= self.ras.len() {
            self.ras.resize(tid + 1, Ras::new(self.cfg.ras_entries as usize));
        }
        self.select(tid);
        let btb = self.btb_peek(pc);
        let mut meta = PredMeta::default();
        let (taken, next) = match info.kind {
            BranchKind::Cond => {
                let pred = self.dir.predict(&self.hist, pc, info, &mut meta);
                (pred, if pred { info.target } else { fallthrough })
            }
            BranchKind::Direct | BranchKind::Call => (true, info.target),
            BranchKind::Return | BranchKind::ReturnCall => {
                let t = self.ras[tid].pop().or(btb).unwrap_or(fallthrough);
                (t != fallthrough, t)
            }
            BranchKind::Indirect | BranchKind::IndirectCall => {
                let t = self.ind.predict(&self.hist, pc, &mut meta).or(btb).unwrap_or(fallthrough);
                (t != fallthrough, t)
            }
        };
        if info.kind.is_call() {
            self.ras[tid].push(fallthrough);
        }
        // A history shared by simultaneous threads is not changed by one
        // thread's wrong path (see `SmtHistories`).
        if self.smt.as_deref().is_none_or(|s| s.per_thread) {
            self.update_histories(pc, info.kind, taken, next);
        }
        next
    }

    /// BTB lookup that leaves the replacement state alone.
    fn btb_peek(&self, pc: Addr) -> Option<Addr> {
        let base = self.btb_set(pc) * self.btb_ways;
        self.btb[base..base + self.btb_ways].iter().find(|e| e.tag == pc).map(|e| e.target)
    }
}

// ----------------------------------------------------------------- registry
/// Declares the predictor modules and lists them by configuration name.
/// Each line names: the configuration name, `module::Type` (the file
/// `bpred/module.rs`, whose type has `fn new(&BpredConfig) -> Self`), and a
/// short display label.
macro_rules! registry {
    (
        direction { $($dname:literal => $dmod:ident :: $dty:ident, $dlabel:literal;)* }
        indirect { $($iname:literal => $imod:ident :: $ity:ident, $ilabel:literal;)* }
    ) => {
        $(pub mod $dmod;)*
        $(pub mod $imod;)*

        /// Registered direction predictors, selectable with `bpred.kind`.
        pub static DIRECTION_PREDICTORS: &[Registration<dyn DirPredictor>] = &[
            $(Registration { name: $dname, label: $dlabel, build: |c| Box::new($dmod::$dty::new(c)) },)*
        ];

        /// Registered indirect-target predictors, selectable with
        /// `bpred.indirect_kind`.
        pub static INDIRECT_PREDICTORS: &[Registration<dyn IndirectPredictor>] = &[
            $(Registration { name: $iname, label: $ilabel, build: |c| Box::new($imod::$ity::new(c)) },)*
        ];
    };
}

registry! {
    direction {
        "static_not_taken" => not_taken::NotTaken, "Static";
        "static_btfn" => btfn::Btfn, "BTFN";
        "bimodal" => bimodal::Bimodal, "Bimodal";
        "gshare" => gshare::Gshare, "gshare";
        "tournament" => tournament::Tournament, "Tournament";
        "tage" => tage::Tage, "TAGE";
        "perfect" => perfect::Perfect, "Oracle";
        "tage_sc_l" => tage_sc_l::TageScL, "TAGE-SC-L";
        "perceptron" => perceptron::Perceptron, "Perceptron";
    }
    indirect {
        "table" => ind_table::PathTable, "Path table";
        "ittage" => ittage::Ittage, "ITTAGE";
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(kind: DirKind, pattern: &[bool], reps: usize) -> f64 {
        let mut b = BranchUnit::new(BpredConfig { kind, ..Default::default() });
        for _ in 0..reps {
            for (i, &t) in pattern.iter().enumerate() {
                let pc = 0x1000 + (i as u64 % 4) * 8;
                b.predict_and_train(pc, &BranchInfo { kind: BranchKind::Cond, taken: t, target: 0x800 });
            }
        }
        b.stats.cond_mispredicts as f64 / b.stats.cond_branches as f64
    }

    #[test]
    fn predictors_learn_loops() {
        // A loop branch: taken 7 times then not taken.
        let pat: Vec<bool> = (0..8).map(|i| i != 7).collect();
        let single_pc = |kind| {
            let mut b = BranchUnit::new(BpredConfig { kind, ..Default::default() });
            for _ in 0..2000 {
                for &t in &pat {
                    b.predict_and_train(0x1000, &BranchInfo { kind: BranchKind::Cond, taken: t, target: 0x800 });
                }
            }
            b.stats.cond_mispredicts as f64 / b.stats.cond_branches as f64
        };
        let bim = single_pc(DirKind::Bimodal);
        let gsh = single_pc(DirKind::Gshare);
        let tage = single_pc(DirKind::Tage);
        assert!((bim - 0.125).abs() < 0.02, "bimodal {bim}");
        assert!(gsh < 0.02, "gshare {gsh}");
        assert!(tage < 0.02, "tage {tage}");
        let sc_l = single_pc(DirKind::TageScL);
        let perc = single_pc(DirKind::Perceptron);
        assert!(sc_l < 0.02, "tage_sc_l {sc_l}");
        assert!(perc < 0.02, "perceptron {perc}");
        assert_eq!(run(DirKind::Perfect, &pat, 10), 0.0);
    }

    #[test]
    fn commit_time_update_trains_late_with_prediction_time_indices() {
        let taken = BranchInfo { kind: BranchKind::Cond, taken: true, target: 0x800 };
        for (update_at, want) in [(UpdateAt::Fetch, 1), (UpdateAt::Commit, 3)] {
            for kind in DirKind::all() {
                let mut b = BranchUnit::new(BpredConfig { kind, update_at, ..Default::default() });
                // Three in-flight instances of a branch whose counters start
                // weakly not-taken: deferred training cannot help the younger ones.
                for _ in 0..3 {
                    b.predict(0, 0x1000, 0x1004, &taken);
                }
                let n = b.stats.cond_mispredicts;
                if kind == DirKind::Bimodal {
                    assert_eq!(n, want, "{kind:?} {update_at:?}");
                }
                for _ in 0..3 {
                    b.commit(0, 0x1000);
                }
                if update_at == UpdateAt::Commit {
                    assert!(b.pending[0].is_empty(), "{kind:?}: every pending update trained");
                }
            }
        }
        // Commits out of step with predictions resynchronise on the PC.
        let mut b = BranchUnit::new(BpredConfig { update_at: UpdateAt::Commit, ..Default::default() });
        b.predict(0, 0x1000, 0x1004, &taken);
        b.predict(0, 0x2000, 0x2004, &taken);
        b.commit(0, 0x2000);
        assert!(b.pending[0].is_empty());
    }

    #[test]
    fn aligned_code_uses_every_pht_entry() {
        // 16 branches 4 bytes apart in a 16-entry bimodal table: the first
        // eight are always taken, the others never. Indexing by `pc >> 1`
        // alone would map branch i and i + 8 to the same counter.
        let mut b = BranchUnit::new(BpredConfig { kind: DirKind::Bimodal, table_bits: 4, ..Default::default() });
        for _ in 0..100 {
            for i in 0..16u64 {
                let info = BranchInfo { kind: BranchKind::Cond, taken: i < 8, target: 0x800 };
                b.predict_and_train(0x1000 + 4 * i, &info);
            }
        }
        assert!(b.stats.cond_mispredicts < 40, "{} mispredicts", b.stats.cond_mispredicts);
    }

    #[test]
    fn return_stacks_are_per_thread() {
        let mut b = BranchUnit::new(BpredConfig::default());
        let call = BranchInfo { kind: BranchKind::Call, taken: true, target: 0x9000 };
        let ret = |to| BranchInfo { kind: BranchKind::Return, taken: true, target: to };
        b.predict(0, 0x1000, 0x1004, &call);
        b.predict(1, 0x2000, 0x2004, &call);
        assert_eq!(b.predict(0, 0x9010, 0, &ret(0x1004)).outcome, Outcome::Correct);
        assert_eq!(b.predict(1, 0x9010, 0, &ret(0x2004)).outcome, Outcome::Correct);
    }

    /// Outcomes of a branch at `pc` predicted for thread `tid`.
    fn smt_step(b: &mut BranchUnit, tid: usize, pc: Addr, taken: bool) -> bool {
        let info = BranchInfo { kind: BranchKind::Cond, taken, target: pc + 0x40 };
        b.predict(tid, pc, pc + 4, &info).outcome == Outcome::Mispredict
    }

    /// With per-thread histories over shared tables, a thread's periodic
    /// branch is predicted as well next to a thread of random branches as
    /// alone; one shared history can let the random outcomes break it.
    #[test]
    fn simultaneous_threads_keep_their_own_histories() {
        for kind in [DirKind::Gshare, DirKind::Tage, DirKind::TageScL, DirKind::Perceptron] {
            let run = |other: bool, per_thread: bool| {
                let mut b = BranchUnit::new(BpredConfig { kind, update_at: UpdateAt::Fetch, ..Default::default() });
                b.set_threads(2, per_thread);
                let mut lcg = 12345u64;
                let mut miss = 0;
                for i in 0..6000u64 {
                    // Thread 0: taken three times, then not taken.
                    let m = smt_step(&mut b, 0, 0x1000, i % 4 != 3);
                    if i >= 2000 {
                        miss += m as u32;
                    }
                    if other {
                        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        smt_step(&mut b, 1, 0x7_3000, lcg >> 63 == 1);
                    }
                }
                miss
            };
            let (alone, per, shared) = (run(false, true), run(true, true), run(true, false));
            assert!(per <= alone + 20, "{kind:?}: {per} mispredictions next to another thread, {alone} alone");
            // gshare indexes with the newest 16 outcomes only: half of them
            // random in a shared history, so the pattern is lost (TAGE and the
            // perceptron learn it anyway from longer histories).
            if kind == DirKind::Gshare {
                assert!(shared > 4 * per + 100, "{kind:?}: shared history {shared}, per-thread {per}");
            }
        }
    }

    /// A thread's wrong path and its repair leave every other thread's
    /// history alone: the same sequence with and without a wrong path in
    /// between predicts identically afterwards.
    #[test]
    fn a_threads_wrong_path_is_repaired_without_touching_the_others() {
        for per_thread in [true, false] {
            let mk = || {
                let mut b = BranchUnit::new(BpredConfig {
                    kind: DirKind::Tage,
                    update_at: UpdateAt::Fetch,
                    ..Default::default()
                });
                b.set_threads(2, per_thread);
                b
            };
            let (mut a, mut r) = (mk(), mk());
            let pattern = |i: u64| !i.is_multiple_of(3);
            let mut outs = (vec![], vec![]);
            for i in 0..3000u64 {
                if i == 1500 {
                    // Thread 0 mispredicts and fetches a wrong path while
                    // thread 1 keeps predicting.
                    a.checkpoint(0);
                    let w = BranchInfo { kind: BranchKind::Cond, taken: true, target: 0x9000 };
                    let call = BranchInfo { kind: BranchKind::Call, taken: true, target: 0xa000 };
                    for k in 0..20 {
                        a.predict_wrong_path(0, 0x8000 + 8 * k, 0x8004 + 8 * k, &w);
                        a.predict_wrong_path(0, 0x8800 + 8 * k, 0x8804 + 8 * k, &call);
                        smt_step(&mut a, 1, 0x5000, pattern(k));
                        smt_step(&mut r, 1, 0x5000, pattern(k));
                    }
                    a.restore(0);
                }
                for (b, o) in [(&mut a, &mut outs.0), (&mut r, &mut outs.1)] {
                    o.push(smt_step(b, 0, 0x1000, pattern(i)));
                    o.push(smt_step(b, 1, 0x2000, !pattern(i)));
                }
            }
            assert_eq!(outs.0, outs.1, "per-thread histories: {per_thread}");
        }
    }

    #[test]
    fn mispredictions_report_the_wrong_path_start() {
        let mut b = BranchUnit::new(BpredConfig { kind: DirKind::StaticNotTaken, ..Default::default() });
        let br = BranchInfo { kind: BranchKind::Cond, taken: true, target: 0x800 };
        // Taken but predicted not taken: the wrong path is the fall-through.
        let p = b.predict(0, 0x1000, 0x1004, &br);
        assert_eq!((p.outcome, p.next_pc), (Outcome::Mispredict, 0x1004));
        let nt = BranchInfo { taken: false, ..br };
        assert_eq!(b.predict(0, 0x1000, 0x1004, &nt).next_pc, 0x1004);
        // A return with an empty stack and no BTB entry falls through.
        let ret = BranchInfo { kind: BranchKind::Return, taken: true, target: 0x5000 };
        let p = b.predict(0, 0x2000, 0x2004, &ret);
        assert_eq!((p.outcome, p.next_pc), (Outcome::Mispredict, 0x2004));
        // Static BTFN predicts a backward branch taken.
        let mut b = BranchUnit::new(BpredConfig { kind: DirKind::StaticBtfn, ..Default::default() });
        let back = BranchInfo { kind: BranchKind::Cond, taken: false, target: 0x800 };
        b.predict(0, 0x1000, 0x1004, &BranchInfo { taken: true, ..back });
        let p = b.predict(0, 0x1000, 0x1004, &back);
        assert_eq!((p.outcome, p.next_pc), (Outcome::Mispredict, 0x800));
    }

    #[test]
    fn wrong_path_predictions_are_repaired_exactly() {
        // Two predictors see the same branch stream; one of them also runs
        // wrong paths between checkpoint and restore. Their predictions
        // must stay identical, for every registered predictor.
        let kinds =
            DirKind::all().map(|k| (k, IndirectKind::Table)).chain(IndirectKind::all().map(|i| (DirKind::Tage, i)));
        for (kind, indirect_kind) in kinds {
            let cfg = BpredConfig { kind, indirect_kind, loop_bits: 3, ..Default::default() };
            let (mut a, mut b) = (BranchUnit::new(cfg.clone()), BranchUnit::new(cfg));
            let mut x = 0x2545_f491u64;
            let mut rnd = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let mut wrong_paths = 0;
            for i in 0..20_000u64 {
                let r = rnd();
                let pc = 0x1000 + (r % 64) * 4;
                let bk = match r % 11 {
                    0 => BranchKind::Call,
                    1 => BranchKind::Return,
                    2 | 3 => BranchKind::Indirect,
                    _ => BranchKind::Cond,
                };
                // Mostly periodic directions so the loop predictor engages.
                let taken = match bk {
                    BranchKind::Cond => (i / 7) % 5 != 0 || (r >> 8) % 9 == 0,
                    _ => true,
                };
                let info = BranchInfo { kind: bk, taken, target: 0x4000 + (r >> 20) % 8 * 64 };
                let pa = a.predict(0, pc, pc + 4, &info);
                let pb = b.predict(0, pc, pc + 4, &info);
                assert_eq!(pa, pb, "{kind:?}/{indirect_kind:?} branch {i}");
                if pb.outcome == Outcome::Mispredict {
                    wrong_paths += 1;
                    b.checkpoint(0);
                    let mut wpc = pb.next_pc;
                    for _ in 0..(rnd() % 40) {
                        let r = rnd();
                        let k = [BranchKind::Cond, BranchKind::Call, BranchKind::Return, BranchKind::Indirect]
                            [(r % 4) as usize];
                        let wi = BranchInfo { kind: k, taken: r & 16 != 0, target: wpc ^ 0x340 };
                        wpc = b.predict_wrong_path(0, wpc, wpc + 4, &wi);
                    }
                    b.restore(0);
                }
                a.commit(0, pc);
                b.commit(0, pc);
            }
            assert!(wrong_paths > 100, "{kind:?}: {wrong_paths} wrong paths");
            assert_eq!(a.stats, b.stats, "{kind:?}/{indirect_kind:?}");
        }
    }

    #[test]
    fn registry_builds_every_predictor_by_name() {
        let names: Vec<&str> = DirKind::all().map(|k| k.name()).collect();
        for want in ["static_not_taken", "tage", "tage_sc_l", "perceptron", "perfect"] {
            assert!(names.contains(&want), "{want} missing from {names:?}");
        }
        let mut uniq = names.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), names.len(), "names are unique");
        for kind in DirKind::all() {
            for indirect_kind in IndirectKind::all() {
                let mut b = BranchUnit::new(BpredConfig { kind, indirect_kind, ..Default::default() });
                b.predict_and_train(0x1000, &BranchInfo { kind: BranchKind::Cond, taken: true, target: 0x800 });
                b.predict_and_train(0x1004, &BranchInfo { kind: BranchKind::Indirect, taken: true, target: 0x900 });
                assert_eq!(b.stats.branches, 2);
            }
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{}\"", kind.name()));
            assert_eq!(serde_json::from_str::<DirKind>(&json).unwrap(), kind);
            assert!(!kind.label().is_empty());
        }
        let e = serde_json::from_str::<DirKind>("\"nope\"").unwrap_err().to_string();
        assert!(e.contains("unknown branch direction predictor `nope` (registered: static_not_taken"), "{e}");
    }

    /// Misprediction rate of branch `pc_of_interest` over the second half of
    /// a stream of (pc, kind, taken, target).
    fn late_rate(cfg: BpredConfig, stream: &[(Addr, BranchKind, bool, Addr)], pc_of_interest: Addr) -> f64 {
        let mut b = BranchUnit::new(cfg);
        let (mut n, mut wrong) = (0u64, 0u64);
        for (i, &(pc, kind, taken, target)) in stream.iter().enumerate() {
            let o = b.predict_and_train(pc, &BranchInfo { kind, taken, target });
            if pc == pc_of_interest && i >= stream.len() / 2 {
                n += 1;
                wrong += (o == Outcome::Mispredict) as u64;
            }
        }
        wrong as f64 / n.max(1) as f64
    }

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    #[test]
    fn loop_predictor_learns_fixed_trip_counts() {
        // A counted loop of 37 iterations whose body holds two
        // data-dependent (random) branches: 111 history bits per loop
        // instance, so no global-history table sees the exit coming. The
        // loop predictor counts iterations and predicts every exit.
        let mut x = 0x9e37_79b9u64;
        let mut stream = Vec::new();
        for _ in 0..600 {
            for it in 0..37 {
                stream.push((0x2000, BranchKind::Cond, xorshift(&mut x) & 1 == 0, 0x2400));
                stream.push((0x2010, BranchKind::Cond, xorshift(&mut x) & 1 == 0, 0x2400));
                stream.push((0x2020, BranchKind::Cond, it != 36, 0x1ff0));
            }
        }
        let tage = late_rate(BpredConfig { kind: DirKind::Tage, ..Default::default() }, &stream, 0x2020);
        let sc_l = late_rate(BpredConfig { kind: DirKind::TageScL, ..Default::default() }, &stream, 0x2020);
        // TAGE misses (about) every exit: 1 in 37.
        assert!(tage > 0.015, "tage {tage}");
        assert!(sc_l < 0.002, "tage_sc_l {sc_l} (tage {tage})");
        // Also with commit-time training and in-flight instances (the
        // speculative iteration count runs ahead of training).
        let mut b = BranchUnit::new(BpredConfig { kind: DirKind::TageScL, ..Default::default() });
        let mut late_wrong = 0;
        let mut inflight = std::collections::VecDeque::new();
        for k in 0..400 {
            for it in 0..37 {
                let p = b.predict(
                    0,
                    0x2020,
                    0x2024,
                    &BranchInfo { kind: BranchKind::Cond, taken: it != 36, target: 0x1ff0 },
                );
                if k >= 200 && p.outcome == Outcome::Mispredict {
                    late_wrong += 1;
                }
                inflight.push_back(0x2020);
                if inflight.len() > 12 {
                    b.commit(0, inflight.pop_front().unwrap());
                }
            }
        }
        assert_eq!(late_wrong, 0, "commit-time training");
    }

    #[test]
    fn perceptron_learns_distant_linearly_separable_correlations() {
        // Random branches; every tenth branch is the branch of interest,
        // whose outcome is the majority of three outcomes 19, 33 and 52
        // conditional branches back: linearly separable, far beyond a
        // 16-bit gshare history, and buried in random history bits.
        let mut x = 0x1234_5678_9abcu64;
        let mut stream = Vec::new();
        let mut hist: Vec<bool> = vec![false; 64];
        for i in 0..400_000u64 {
            let (pc, taken) = if i % 10 == 9 {
                let n = hist.len();
                let votes = [19, 33, 52].iter().filter(|&&a| hist[n - a]).count();
                (0x3000, votes >= 2)
            } else {
                (0x4000 + (i % 10) * 0x10, xorshift(&mut x) & 1 == 0)
            };
            hist.push(taken);
            stream.push((pc, BranchKind::Cond, taken, 0x100));
        }
        let gshare = late_rate(BpredConfig { kind: DirKind::Gshare, ..Default::default() }, &stream, 0x3000);
        let perc = late_rate(BpredConfig { kind: DirKind::Perceptron, ..Default::default() }, &stream, 0x3000);
        assert!(gshare > 0.4, "gshare {gshare}");
        assert!(perc < 0.1, "perceptron {perc} (gshare {gshare})");
    }

    #[test]
    fn ittage_beats_the_path_table_on_a_dispatch_loop() {
        // An interpreter: an indirect jump dispatches to one of four
        // handlers; each handler runs a counted inner loop (five taken
        // branches that flood the path history) and jumps back. The
        // bytecode repeats with period 12, and the next handler depends on
        // the last three, not just the last one.
        let program = [0u64, 1, 2, 0, 1, 3, 0, 2, 1, 0, 2, 3];
        let mut stream = Vec::new();
        for _ in 0..3000 {
            for &op in &program {
                let h = 0x10000 + op * 0x100;
                stream.push((0x8000, BranchKind::Indirect, true, h));
                for it in 0..6 {
                    stream.push((h + 0x10, BranchKind::Cond, it != 5, h));
                }
                stream.push((h + 0x20, BranchKind::Direct, true, 0x8000));
            }
        }
        let table =
            late_rate(BpredConfig { indirect_kind: IndirectKind::Table, ..Default::default() }, &stream, 0x8000);
        let ittage =
            late_rate(BpredConfig { indirect_kind: IndirectKind::Ittage, ..Default::default() }, &stream, 0x8000);
        assert!(table > 0.2, "table {table}");
        assert!(ittage < 0.02, "ittage {ittage} (table {table})");
    }

    #[test]
    fn ras_predicts_returns() {
        let mut b = BranchUnit::new(BpredConfig::default());
        for i in 0..10u64 {
            let call = 0x1000 + i * 0x10;
            b.predict_and_train(call, &BranchInfo { kind: BranchKind::Call, taken: true, target: 0x9000 });
            let o =
                b.predict_and_train(0x9010, &BranchInfo { kind: BranchKind::Return, taken: true, target: call + 4 });
            assert_eq!(o, Outcome::Correct);
        }
    }
}
