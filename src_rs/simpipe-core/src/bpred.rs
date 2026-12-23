//! Branch prediction: direction predictors (static, bimodal, gshare,
//! tournament, TAGE, perfect), a set-associative BTB, a return address
//! stack and a path-history indirect target predictor.
//!
//! The frontend model asks [`BranchUnit::predict`] for every control
//! micro-op at fetch time with the *actual* outcome known
//! (functional-first), and receives the resulting [`Outcome`]: correct,
//! a cheap decode-time redirect (BTB miss on a direct branch) or a full
//! misprediction resolved at execute.
//!
//! The tables are trained either at prediction time (`update_at = fetch`)
//! or when the branch commits (`update_at = commit`). In the latter case
//! the table indices computed at prediction time travel with the branch,
//! so the update uses the history the prediction saw, as hardware does.
//! Global and path histories are always updated at prediction time (the
//! stream is the correct path, so speculative history is exact).

use serde::{Deserialize, Serialize};

use crate::types::{Addr, BranchInfo, BranchKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DirKind {
    /// Always predict not-taken.
    StaticNotTaken,
    /// Backward taken, forward not taken.
    StaticBtfn,
    Bimodal,
    Gshare,
    /// Alpha 21264-style local/global tournament.
    Tournament,
    /// TAGE (tagged geometric history lengths).
    Tage,
    /// Oracle direction (upper bound studies).
    Perfect,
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
    /// log2 of indirect-target predictor entries.
    pub indirect_bits: u32,
    /// TAGE: number of tagged tables and their log2 sizes.
    pub tage_tables: u32,
    pub tage_table_bits: u32,
    pub tage_tag_bits: u32,
    pub tage_max_history: u32,
    /// When the direction and indirect-target tables are trained.
    pub update_at: UpdateAt,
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
            tage_tag_bits: 10,
            tage_max_history: 200,
            // Hardware trains at retirement (or resolution); the delay costs
            // up to ~1% more mispredictions on the bundled benchmarks.
            update_at: UpdateAt::Commit,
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

#[inline]
fn ctr_update(c: &mut u8, taken: bool, max: u8) {
    if taken {
        if *c < max {
            *c += 1;
        }
    } else if *c > 0 {
        *c -= 1;
    }
}

// ------------------------------------------------------------------ history
/// Long global history as a ring of bits with on-demand folding.
#[derive(Clone)]
struct GHist {
    bits: Vec<u64>,
    len: usize,
    head: usize, // index of newest bit
}

impl GHist {
    fn new(len: usize) -> Self {
        let len = len.max(64);
        GHist { bits: vec![0; len.div_ceil(64)], len: len.div_ceil(64) * 64, head: 0 }
    }
    #[inline]
    fn push(&mut self, taken: bool) {
        self.head = (self.head + 1) % self.len;
        let (w, b) = (self.head / 64, self.head % 64);
        if taken {
            self.bits[w] |= 1 << b;
        } else {
            self.bits[w] &= !(1 << b);
        }
    }
    #[inline]
    fn get(&self, age: usize) -> u64 {
        let i = (self.head + self.len - age) % self.len;
        (self.bits[i / 64] >> (i % 64)) & 1
    }
}

/// Incrementally maintained folded history (Seznec's circular shift register).
#[derive(Clone, Copy, Default)]
struct Folded {
    comp: u64,
    orig_len: usize,
    comp_len: u32,
    outpoint: u32,
}

impl Folded {
    fn new(orig_len: usize, comp_len: u32) -> Self {
        Folded { comp: 0, orig_len, comp_len, outpoint: (orig_len as u32) % comp_len }
    }
    /// Call after the newest bit was pushed into `h`.
    #[inline]
    fn update(&mut self, h: &GHist) {
        let newb = h.get(0);
        let oldb = h.get(self.orig_len);
        self.comp = (self.comp << 1) | newb;
        self.comp ^= oldb << self.outpoint;
        self.comp ^= self.comp >> self.comp_len;
        self.comp &= (1u64 << self.comp_len) - 1;
    }
}

// --------------------------------------------------------------------- TAGE
#[derive(Clone, Copy, Default)]
struct TageEntry {
    /// Allocated entries only: an empty entry never matches (tag 0 is a valid tag).
    valid: bool,
    tag: u16,
    ctr: i8, // 3-bit signed: -4..3
    useful: u8,
}

const MAX_TAGE_TABLES: usize = 16;

/// Table indices and tags of one branch, computed at prediction time.
#[derive(Clone, Copy)]
struct TageIdx {
    base: u32,
    idx: [u32; MAX_TAGE_TABLES],
    tag: [u16; MAX_TAGE_TABLES],
}

#[derive(Clone)]
struct Tage {
    base: Vec<u8>,
    tables: Vec<Vec<TageEntry>>,
    table_bits: u32,
    tag_bits: u32,
    base_bits: u32,
    use_alt_on_na: i8,
    tick: u32,
    rng: u32,
    // Incremental folded histories (index and two tag folds per table).
    folds: Vec<[Folded; 3]>,
}

impl Tage {
    fn new(cfg: &BpredConfig) -> Self {
        let n = cfg.tage_tables.clamp(1, MAX_TAGE_TABLES as u32) as usize;
        let min_h = 4.0f64;
        let max_h = cfg.tage_max_history.max(8) as f64;
        let hist_len: Vec<usize> = (0..n)
            .map(|i| {
                if n == 1 {
                    max_h as usize
                } else {
                    (min_h * (max_h / min_h).powf(i as f64 / (n - 1) as f64)).round() as usize
                }
            })
            .collect();
        let tb = cfg.tage_table_bits;
        let tg = cfg.tage_tag_bits.clamp(4, 16);
        let folds =
            hist_len.iter().map(|&l| [Folded::new(l, tb), Folded::new(l, tg), Folded::new(l, tg - 1)]).collect();
        Tage {
            // Weakly not-taken: unseen branches fall through, as fetch does.
            base: vec![1; 1 << cfg.table_bits],
            tables: vec![vec![TageEntry::default(); 1 << cfg.tage_table_bits]; n],
            table_bits: cfg.tage_table_bits,
            tag_bits: cfg.tage_tag_bits.clamp(4, 16),
            base_bits: cfg.table_bits,
            use_alt_on_na: 0,
            tick: 0,
            rng: 0x1234_5678,
            folds,
        }
    }

    fn on_push(&mut self, h: &GHist) {
        for f in self.folds.iter_mut() {
            f[0].update(h);
            f[1].update(h);
            f[2].update(h);
        }
    }

    #[inline]
    fn index(&self, t: usize, pc: Addr) -> usize {
        let p = pc >> 1;
        ((p ^ (p >> (self.table_bits as u64 - t as u64 % self.table_bits as u64).max(1)) ^ self.folds[t][0].comp)
            as usize)
            & ((1 << self.table_bits) - 1)
    }
    #[inline]
    fn tag(&self, t: usize, pc: Addr) -> u16 {
        let p = pc >> 1;
        ((p ^ self.folds[t][1].comp ^ (self.folds[t][2].comp << 1)) & ((1 << self.tag_bits) - 1)) as u16
    }

    /// Indices and tags of `pc` under the current history.
    fn indices(&self, pc: Addr) -> TageIdx {
        let mut x = TageIdx {
            base: (pc_index(pc, self.base_bits) as u32),
            idx: [0; MAX_TAGE_TABLES],
            tag: [0; MAX_TAGE_TABLES],
        };
        for t in 0..self.tables.len() {
            x.idx[t] = self.index(t, pc) as u32;
            x.tag[t] = self.tag(t, pc);
        }
        x
    }

    /// Returns (prediction, provider, alt prediction, provider weak?).
    fn lookup(&self, x: &TageIdx) -> (bool, Option<usize>, bool, bool) {
        let base_pred = self.base[x.base as usize] >= 2;
        let mut provider = None;
        let mut alt = None;
        for t in (0..self.tables.len()).rev() {
            let e = &self.tables[t][x.idx[t] as usize];
            if e.valid && e.tag == x.tag[t] {
                if provider.is_none() {
                    provider = Some(t);
                } else {
                    alt = Some(t);
                    break;
                }
            }
        }
        let alt_pred = match alt {
            Some(a) => self.tables[a][x.idx[a] as usize].ctr >= 0,
            None => base_pred,
        };
        match provider {
            Some(p) => {
                let e = &self.tables[p][x.idx[p] as usize];
                let weak = e.ctr == 0 || e.ctr == -1;
                let pred = if weak && e.useful == 0 && self.use_alt_on_na >= 0 { alt_pred } else { e.ctr >= 0 };
                (pred, Some(p), alt_pred, weak)
            }
            None => (base_pred, None, base_pred, false),
        }
    }

    /// Train with the indices the prediction used (the tables may have
    /// changed since, as in hardware that updates at commit).
    fn update(&mut self, x: &TageIdx, taken: bool) {
        let (pred, provider, alt_pred, weak) = self.lookup(x);
        if let Some(p) = provider {
            let idx = x.idx[p] as usize;
            let provider_pred = self.tables[p][idx].ctr >= 0;
            if weak && self.tables[p][idx].useful == 0 && provider_pred != alt_pred {
                let delta = if alt_pred == taken { 1 } else { -1 };
                self.use_alt_on_na = (self.use_alt_on_na + delta).clamp(-8, 7);
            }
            let e = &mut self.tables[p][idx];
            if taken {
                e.ctr = (e.ctr + 1).min(3);
            } else {
                e.ctr = (e.ctr - 1).max(-4);
            }
            if provider_pred != alt_pred {
                if provider_pred == taken {
                    e.useful = (e.useful + 1).min(3);
                } else {
                    e.useful = e.useful.saturating_sub(1);
                }
            }
        } else {
            ctr_update(&mut self.base[x.base as usize], taken, 3);
        }
        // Allocate on misprediction in a longer-history table.
        if pred != taken {
            let start = provider.map(|p| p + 1).unwrap_or(0);
            let mut allocated = false;
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let skip = (self.rng & 1) as usize;
            for t in (start + skip.min(self.tables.len().saturating_sub(start + 1)))..self.tables.len() {
                let e = &mut self.tables[t][x.idx[t] as usize];
                if e.useful == 0 {
                    *e = TageEntry { valid: true, tag: x.tag[t], ctr: if taken { 0 } else { -1 }, useful: 0 };
                    allocated = true;
                    break;
                }
            }
            if !allocated {
                for t in start..self.tables.len() {
                    let e = &mut self.tables[t][x.idx[t] as usize];
                    e.useful = e.useful.saturating_sub(1);
                }
            }
        }
        // Periodic useful-bit aging.
        self.tick += 1;
        if self.tick >= 256 * 1024 {
            self.tick = 0;
            for t in &mut self.tables {
                for e in t.iter_mut() {
                    e.useful >>= 1;
                }
            }
        }
    }
}

/// Direct-mapped table index of a branch PC. Instructions are at least 2
/// bytes apart, so bit 0 is dropped; the bits above the index are folded in
/// so code aligned to 4 bytes (RISC-V without C, x86 jump targets) still
/// uses every entry.
#[inline]
fn pc_index(pc: Addr, bits: u32) -> usize {
    let p = pc >> 1;
    ((p ^ (p >> bits)) as usize) & ((1usize << bits) - 1)
}

// ---------------------------------------------------------------- the unit
#[derive(Clone)]
struct BtbEntry {
    tag: Addr,
    target: Addr,
    lru: u32,
}

/// Direction-predictor state a prediction read, for training it later.
#[derive(Clone, Copy)]
enum DirMeta {
    None,
    /// Bimodal or gshare counter.
    Pht(u32),
    Tournament {
        li: u32,
        lh: u32,
        gi: u32,
        ci: u32,
    },
    Tage(TageIdx),
}

/// A predicted branch whose table update is still due.
#[derive(Clone, Copy)]
struct Pending {
    pc: Addr,
    taken: bool,
    target: Addr,
    dir: DirMeta,
    /// Indirect-target table slot (`u32::MAX` = none).
    ind: u32,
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
}

#[derive(Clone)]
pub struct BranchUnit {
    pub cfg: BpredConfig,
    pht: Vec<u8>,
    // Tournament
    local_hist: Vec<u16>,
    local_pht: Vec<u8>,
    chooser: Vec<u8>,
    ghist: GHist,
    /// Newest 64 global-history bits as a shift register.
    ghr: u64,
    tage: Option<Tage>,
    btb: Vec<BtbEntry>,
    btb_sets: usize,
    btb_ways: usize,
    btb_clock: u32,
    /// Level-0 BTB: (branch PC, last use), most recent taken branches.
    l0: Vec<(Addr, u32)>,
    ras: Vec<Ras>,
    indirect: Vec<(Addr, Addr)>,
    path_hist: u64,
    /// Updates waiting for their branch to commit, per hardware thread.
    pending: Vec<std::collections::VecDeque<Pending>>,
    pub stats: BpredStats,
}

impl BranchUnit {
    pub fn new(cfg: BpredConfig) -> Self {
        let pht_size = 1usize << cfg.table_bits.clamp(4, 24);
        let ways = cfg.btb_assoc.max(1) as usize;
        let sets = ((cfg.btb_entries.max(1) as usize) / ways).max(1).next_power_of_two();
        let tage = if cfg.kind == DirKind::Tage { Some(Tage::new(&cfg)) } else { None };
        let hist_len = cfg.tage_max_history.max(cfg.history_bits) as usize + 64;
        BranchUnit {
            pht: vec![1; pht_size],
            local_hist: vec![0; 1024],
            local_pht: vec![1; 1024],
            chooser: vec![2; pht_size],
            ghist: GHist::new(hist_len),
            ghr: 0,
            tage,
            btb: vec![BtbEntry { tag: Addr::MAX, target: 0, lru: 0 }; sets * ways],
            btb_sets: sets,
            btb_ways: ways,
            btb_clock: 0,
            l0: Vec::with_capacity(cfg.btb_l0_entries as usize),
            ras: vec![Ras::new(cfg.ras_entries as usize)],
            indirect: vec![(Addr::MAX, 0); 1 << cfg.indirect_bits.clamp(2, 20)],
            path_hist: 0,
            pending: Vec::new(),
            stats: BpredStats::default(),
            cfg,
        }
    }

    #[inline]
    fn ghist_bits(&self) -> u64 {
        self.ghr & ((1u64 << self.cfg.history_bits.clamp(1, 63)) - 1)
    }

    #[inline]
    /// PHT index. History longer than the index is XOR-folded so every
    /// history bit contributes (gshare/tournament with `history_bits` >
    /// `table_bits`).
    fn pht_idx(&self, pc: Addr, hist: u64) -> usize {
        let bits = self.pht.len().trailing_zeros();
        let mut h = hist;
        let mut folded = 0u64;
        while h != 0 {
            folded ^= h & ((1u64 << bits) - 1);
            h >>= bits;
        }
        (pc_index(pc, bits) ^ folded as usize) & (self.pht.len() - 1)
    }

    /// Direction prediction and the table state it read.
    fn predict_dir(&self, pc: Addr, info: &BranchInfo) -> (bool, DirMeta) {
        match self.cfg.kind {
            DirKind::StaticNotTaken => (false, DirMeta::None),
            DirKind::StaticBtfn => (info.target < pc, DirMeta::None),
            DirKind::Perfect => (info.taken, DirMeta::None),
            DirKind::Bimodal | DirKind::Gshare => {
                let h = if self.cfg.kind == DirKind::Gshare { self.ghist_bits() } else { 0 };
                let i = self.pht_idx(pc, h);
                (self.pht[i] >= 2, DirMeta::Pht(i as u32))
            }
            DirKind::Tournament => {
                let li = pc_index(pc, self.local_hist.len().trailing_zeros());
                let lh = self.local_hist[li] as usize & (self.local_pht.len() - 1);
                let local = self.local_pht[lh] >= 2;
                let g = self.ghist_bits();
                let gi = self.pht_idx(0, g);
                let global = self.pht[gi] >= 2;
                let ci = (g as usize) & (self.chooser.len() - 1);
                let pred = if self.chooser[ci] >= 2 { global } else { local };
                (pred, DirMeta::Tournament { li: li as u32, lh: lh as u32, gi: gi as u32, ci: ci as u32 })
            }
            DirKind::Tage => {
                let t = self.tage.as_ref().unwrap();
                let x = t.indices(pc);
                (t.lookup(&x).0, DirMeta::Tage(x))
            }
        }
    }

    fn train_dir(&mut self, meta: &DirMeta, taken: bool) {
        match *meta {
            DirMeta::None => {}
            DirMeta::Pht(i) => ctr_update(&mut self.pht[i as usize], taken, 3),
            DirMeta::Tournament { li, lh, gi, ci } => {
                let (li, lh, gi, ci) = (li as usize, lh as usize, gi as usize, ci as usize);
                let local = self.local_pht[lh] >= 2;
                let global = self.pht[gi] >= 2;
                if local != global {
                    ctr_update(&mut self.chooser[ci], global == taken, 3);
                }
                ctr_update(&mut self.local_pht[lh], taken, 3);
                ctr_update(&mut self.pht[gi], taken, 3);
                self.local_hist[li] = (self.local_hist[li] << 1) | taken as u16;
            }
            DirMeta::Tage(ref x) => self.tage.as_mut().unwrap().update(x, taken),
        }
    }

    fn train(&mut self, p: &Pending) {
        self.train_dir(&p.dir, p.taken);
        if p.ind != u32::MAX {
            self.indirect[p.ind as usize] = (p.pc, p.target);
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

    /// Look up and update the level-0 BTB for a taken branch; true on a hit.
    fn l0_access(&mut self, pc: Addr) -> bool {
        let cap = self.cfg.btb_l0_entries as usize;
        if cap == 0 {
            return false;
        }
        let clock = self.btb_clock;
        if let Some(e) = self.l0.iter_mut().find(|e| e.0 == pc) {
            e.1 = clock;
            return true;
        }
        if self.l0.len() < cap {
            self.l0.push((pc, clock));
        } else {
            let v = (0..self.l0.len()).max_by_key(|&i| clock.wrapping_sub(self.l0[i].1)).unwrap();
            self.l0[v] = (pc, clock);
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
                self.train(&p);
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

    fn predict_inner(&mut self, tid: usize, pc: Addr, ret: Addr, info: &BranchInfo, defer: bool) -> Prediction {
        self.stats.branches += 1;
        if tid >= self.ras.len() {
            self.ras.resize(tid + 1, Ras::new(self.cfg.ras_entries as usize));
        }
        let btb = self.btb_lookup(pc);
        let mut pend = Pending { pc, taken: info.taken, target: info.target, dir: DirMeta::None, ind: u32::MAX };
        let outcome = match info.kind {
            BranchKind::Cond => {
                self.stats.cond_branches += 1;
                let (pred, meta) = self.predict_dir(pc, info);
                pend.dir = meta;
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
                if pred == Some(info.target) {
                    Outcome::Correct
                } else {
                    self.stats.return_mispredicts += 1;
                    Outcome::Mispredict
                }
            }
            BranchKind::Indirect | BranchKind::IndirectCall => {
                self.stats.indirect += 1;
                let n = self.indirect.len();
                let idx = (((pc >> 1) ^ self.path_hist) as usize) & (n - 1);
                let e = self.indirect[idx];
                let pred = if e.0 == pc { Some(e.1) } else { btb };
                pend.ind = idx as u32;
                if pred == Some(info.target) {
                    Outcome::Correct
                } else {
                    self.stats.indirect_mispredicts += 1;
                    Outcome::Mispredict
                }
            }
        };
        if defer {
            if tid >= self.pending.len() {
                self.pending.resize_with(tid + 1, Default::default);
            }
            self.pending[tid].push_back(pend);
        } else {
            self.train(&pend);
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
        if info.kind == BranchKind::Cond {
            self.ghist.push(info.taken);
            self.ghr = (self.ghr << 1) | info.taken as u64;
            if let Some(t) = self.tage.as_mut() {
                t.on_push(&self.ghist);
            }
        }
        if info.taken {
            self.path_hist = (self.path_hist << 2) ^ (info.target >> 2);
            self.path_hist &= 0xffff;
        }
        match outcome {
            Outcome::Mispredict => self.stats.mispredicts += 1,
            Outcome::DecodeRedirect => self.stats.decode_redirects += 1,
            Outcome::Correct => {}
        }
        Prediction { outcome, bubble }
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
        assert_eq!(run(DirKind::Perfect, &pat, 10), 0.0);
    }

    #[test]
    fn commit_time_update_trains_late_with_prediction_time_indices() {
        let taken = BranchInfo { kind: BranchKind::Cond, taken: true, target: 0x800 };
        for (update_at, want) in [(UpdateAt::Fetch, 1), (UpdateAt::Commit, 3)] {
            for kind in [DirKind::Bimodal, DirKind::Gshare, DirKind::Tournament, DirKind::Tage] {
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
        let call = |pc| BranchInfo { kind: BranchKind::Call, taken: true, target: 0x9000 };
        let ret = |to| BranchInfo { kind: BranchKind::Return, taken: true, target: to };
        b.predict(0, 0x1000, 0x1004, &call(0x1000));
        b.predict(1, 0x2000, 0x2004, &call(0x2000));
        assert_eq!(b.predict(0, 0x9010, 0, &ret(0x1004)).outcome, Outcome::Correct);
        assert_eq!(b.predict(1, 0x9010, 0, &ret(0x2004)).outcome, Outcome::Correct);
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
