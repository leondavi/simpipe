---
title: Extending simpipe
description: How to add your own components to the simulator engine - branch predictors, cache replacement policies and prefetchers - each in one new Rust file and one registration line, with complete worked examples.
lede: Want to try your own branch predictor, replacement policy or prefetcher? Each one sits behind a small Rust trait with a registry, so a new design is one source file plus one registration line. Once it's registered, you can select it from the configuration, the CLI, Python and the GUI just like the built-in ones, and the core of the simulator stays untouched.
---

The pattern is the same for all three kinds of plug-in: implement the trait, register the type, rebuild, and select it by name. Then compare it with the built-in designs using the tools you already know (`simpipe sweep`, `sp.sweep` or the GUI's Sweep tab), on the bundled benchmarks or your own programs.

You'll need a Rust toolchain and a checkout of the repository (see [Build from source](quick-start.html#build-from-source)). The [architecture guide](architecture.html) explains how the rest of the engine fits around these components.

## Adding a branch predictor {#branch-predictor}

The branch unit (`src_rs/simpipe-core/src/bpred/`) owns everything that's common to every predictor:

- the BTB (branch target buffer) and level-0 BTB;
- the return-address stack;
- the global and path histories;
- the queue of updates waiting for their branch to commit;
- the save and restore of speculative state around a wrong path.

That leaves a predictor with just its own job: deciding directions (or targets) and learning from outcomes. Two traits in `bpred/api.rs` define the interface:

| Trait | Predicts | Selected by |
|---|---|---|
| `DirPredictor` | the direction of conditional branches | `bpred.kind` |
| `IndirectPredictor` | the target of indirect jumps and calls (returns use the return stack) | `bpred.indirect_kind` |

The built-in predictors use exactly the same interface: `static_not_taken`, `static_btfn`, `bimodal`, `gshare`, `tournament`, `tage`, `perfect`, `tage_sc_l` and `perceptron` for directions, and `table` and `ittage` for indirect targets. Each lives in its own file in that directory, so the one closest to your idea is a good starting point.

### The direction-predictor contract

```rust title="bpred/api.rs (abridged)"
pub trait DirPredictor: Send + DirClone {
    fn predict(&self, h: &History, pc: Addr, info: &BranchInfo, meta: &mut PredMeta) -> bool;
    fn train(&mut self, pc: Addr, taken: bool, meta: &PredMeta);
    fn update_history(&mut self, _h: &History, _pc: Addr, _taken: bool) {}
    fn checkpoint(&mut self) {}
    fn restore(&mut self) {}
}
```

The branch unit calls the methods in this order for every conditional branch. Getting the order right is most of the work:

{.steps}
1. **`predict`** at fetch. It reads the tables and must not change them: it also serves wrong-path fetch, which never trains. Record whatever training will need (table indices, tags, a sum) in `meta`, which has room for 20 32-bit words (`meta.w`) and 32 16-bit slots (`meta.h`).
2. **`train`** once per correct-path branch, with the outcome and the same `meta`. With `bpred.update_at = commit` (the default) this happens when the branch commits, possibly after younger branches were predicted, so use the indices saved in `meta` rather than recomputing them from the current history.
3. **`update_history`** after the prediction, with the direction fetch follows: the actual outcome on the correct path, the predicted one on a wrong path. The shared `History` (a long direction history, the newest 64 outcomes as `ghr`, and a path history of taken targets) has already been updated. Override this only if the predictor keeps history of its own.
4. **`checkpoint`** and **`restore`** bracket a wrong path when the out-of-order core executes wrong-path instructions. `restore` must put back exactly the state `update_history` changed since `checkpoint`; the shared `History` is saved by the branch unit itself.

`api.rs` also has helpers the built-in predictors use: saturating counters (`ctr_update`, `sctr_update`), PC hashing (`pc_index`), history folding (`fold`, and `Folded` for incrementally folded long histories), and `geometric` for TAGE-style history lengths.

### Worked example: gselect

gselect indexes a table of 2-bit counters with low PC bits concatenated with the most recent global history bits (gshare XORs them instead). The whole predictor fits in one short file:

```rust title="src_rs/simpipe-core/src/bpred/gselect.rs"
//! gselect: 2-bit counters indexed by low PC bits concatenated with the
//! newest global history bits.

use super::api::*;
use super::BpredConfig;
use crate::types::{Addr, BranchInfo};

#[derive(Clone)]
pub struct Gselect {
    pht: Vec<u8>,
    hist_bits: u32,
    pc_bits: u32,
}

impl Gselect {
    /// Every predictor has this constructor. It may read any `bpred.*`
    /// key; here the table size and history length are reused.
    pub fn new(cfg: &BpredConfig) -> Self {
        let bits = cfg.table_bits.clamp(4, 24);
        let hist_bits = cfg.history_bits.min(bits - 2);
        Gselect { pht: vec![1; 1 << bits], hist_bits, pc_bits: bits - hist_bits }
    }
}

impl DirPredictor for Gselect {
    fn predict(&self, h: &History, pc: Addr, _info: &BranchInfo, meta: &mut PredMeta) -> bool {
        let hist = (h.ghr & ((1 << self.hist_bits) - 1)) as usize;
        let i = (pc_index(pc, self.pc_bits) << self.hist_bits) | hist;
        meta.w[0] = i as u32; // the entry to train
        self.pht[i] >= 2
    }

    fn train(&mut self, _pc: Addr, taken: bool, meta: &PredMeta) {
        ctr_update(&mut self.pht[meta.w[0] as usize], taken, 3);
    }
    // No private history: update_history, checkpoint and restore keep
    // their empty defaults.
}
```

Register it with one line in the `registry!` list at the end of `bpred/mod.rs`. The line gives the configuration name, the file and type, and the label the GUI shows; the macro also declares the module:

```rust title="src_rs/simpipe-core/src/bpred/mod.rs"
registry! {
    direction {
        "static_not_taken" => not_taken::NotTaken, "Static";
        // ... the built-in predictors ...
        "gselect" => gselect::Gselect, "gselect";
    }
    indirect {
        "table" => ind_table::PathTable, "Path table";
        "ittage" => ittage::Ittage, "ITTAGE";
    }
}
```

Rebuild (`cargo build --release -p simpipe-cli`), and the predictor is selectable everywhere a built-in one is:

```shell
simpipe run coremark -p ooo-medium -s bpred.kind=gselect
simpipe sweep examples/riscv/branchy.s --param bpred.kind=gshare,gselect,tage
```

In Python use `cfg["bpred.kind"] = "gselect"`; the GUI's configuration editor lists it in the predictor menu. A misspelled name, or one used with a binary built before you registered it, is rejected with the list of registered predictors:

```output
simpipe: config error: bpred.kind: unknown branch direction predictor `gselect` (registered: static_not_taken, static_btfn, bimodal, gshare, tournament, tage, perfect, tage_sc_l, perceptron)
```

### Predictors with private history

A predictor that keeps history of its own (a local-history table updated at prediction time, folded histories, the speculative iteration counts of a loop predictor) updates it in `update_history` and saves it in `checkpoint`. A minimal pattern, for a predictor with a private 64-bit history register:

```rust
fn update_history(&mut self, _h: &History, _pc: Addr, taken: bool) {
    self.my_hist = (self.my_hist << 1) | taken as u64;
}
fn checkpoint(&mut self) {
    self.saved_hist = self.my_hist;
}
fn restore(&mut self) {
    self.my_hist = self.saved_hist;
}
```

Keep the saved state small, since it's copied at every misprediction while wrong-path execution is on.

You get one safety net for free. The test `wrong_path_predictions_are_repaired_exactly` in `bpred/mod.rs` runs every registered predictor through random wrong paths and checks that its predictions are unchanged afterwards, so it covers a new predictor automatically. To check that your predictor learns what it should, follow the tests next to the built-in ones, which compare misprediction rates on synthetic branch streams with closed-form expectations.

### Indirect-target predictors

`IndirectPredictor` follows the same conventions. `predict` returns `Option<Addr>`; `None` falls back to the BTB. `train` receives the actual target, and `update_history` is called for every control-flow instruction fetch follows, with its kind, direction and next fetch address, so a predictor can build a history of targets as `ittage.rs` does. Register it in the `indirect` list and select it with `bpred.indirect_kind`.

### Configuration keys

A predictor may read any existing `bpred.*` key. To add a key of its own, add the field to `BpredConfig` in `bpred/mod.rs` with a default, a range check in `SimConfig::validate` (`config.rs`), and a line in `docs/tools/config_reference.py`, which fails the documentation build for undocumented keys. Every key is then settable with `-s bpred.my_key=...`, from Python and in the GUI.

## Adding a cache policy or prefetcher

Replacement policies and prefetchers are where many cache studies start, so they are plug-ins of the cache model in `src_rs/simpipe-core/src/mem/`:

| Directory | Trait | Built in |
| --- | --- | --- |
| `mem/replacement/` | `ReplacementPolicy` | `lru`, `plru`, `srrip`, `random`, `drrip`, `ship` |
| `mem/prefetch/` | `PrefetchPolicy` | `next_line`, `stride`, `stream`, `best_offset` |

The cache core (`mem/cache.rs`) keeps the tags, the dirty bits, the MSHRs (miss status holding registers), the ports and every statistic. It asks the policy only the questions that are the policy's to answer, and tells it about the events that change its state. Your code never has to deal with timing or bookkeeping. A configuration names a plug-in by the name of its file:

```toml
[mem.l2]
replacement = "my_policy"
prefetcher = { kind = "my_prefetcher", degree = 2 }
```

Configurations are checked against the registry, so a misspelled name is reported with the list of valid ones, and a prefetcher checks its own parameters before the run starts.

### How the cache uses a replacement policy

A replacement policy implements three required methods and two optional ones. `set` and `way` identify a line; a policy keeps its own state per line, usually in a flat vector of `sets x ways` entries indexed by `Geometry::idx(set, way)`.

| Method | Called when |
| --- | --- |
| `on_hit(set, way, access)` | A demand access hits the line. Hits by write-backs and by an upper level's prefetches are not reported, so they do not promote the line. |
| `on_fill(set, way, access)` | A line is installed. `access.prefetch` marks this cache's own prefetches, `access.writeback` a line written back or a victim from the level above, `access.pc` the instruction behind the request (for a victim moving into an exclusive level, the PC that first brought the line in; 0 when unknown). |
| `victim(set, access)` | The set is full: return the way to replace. The core picks an invalid way itself when there is one, so this is called only when every way is valid. |
| `on_miss(set, access)` | A demand access missed in the set, before any fill (at an exclusive level a miss fills only the level above). The cost a policy can learn from: DRRIP trains its selector here. Optional. |
| `on_evict(set, way)` | A valid line leaves: it was replaced, back-invalidated by an inclusive level below, or moved up by an exclusive level. Optional. |

The trait requires `Clone + Send + Sync` (caches are cloned and may be simulated on several host threads); deriving `Clone` on the policy's struct is enough.

### Worked example: an LRU-insertion policy

The LRU insertion policy (LIP, from the adaptive insertion work of Qureshi et al., ISCA 2007) is LRU with one change: a new line goes in at the least recently used position instead of the most recent one, and moves up only if it is hit. A loop larger than the cache then keeps most of its lines, where plain LRU evicts each one just before its reuse.

Create `src_rs/simpipe-core/src/mem/replacement/lip.rs`:

```rust
//! LRU insertion policy: LRU, but new lines enter at the LRU position and
//! are promoted only by a hit.

use super::{Geometry, LineAccess, ReplacementPolicy};

#[derive(Clone)]
pub struct Lip {
    ways: usize,
    clock: u64,
    /// Time of each line's last promotion (0 = inserted, never hit).
    stamp: Vec<u64>,
}

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    Box::new(Lip { ways: g.ways, clock: 0, stamp: vec![0; g.lines()] })
}

impl ReplacementPolicy for Lip {
    fn on_hit(&mut self, set: usize, way: usize, _: &LineAccess) {
        self.clock += 1;
        self.stamp[set * self.ways + way] = self.clock;
    }

    fn on_fill(&mut self, set: usize, way: usize, _: &LineAccess) {
        // Insert at the LRU position: older than every line in use.
        self.stamp[set * self.ways + way] = 0;
    }

    fn victim(&mut self, set: usize, _: &LineAccess) -> usize {
        let base = set * self.ways;
        (0..self.ways).min_by_key(|&w| self.stamp[base + w]).unwrap_or(0)
    }
}
```

Then register it with one line in the `policies!` list of `mem/replacement/mod.rs`:

```rust
policies! {
    lru => "Least recently used.",
    // ... the built-in policies ...
    lip => "LRU insertion: new lines enter at the LRU position.",
}
```

The macro declares the module and adds it to the registry under the file's name. Rebuild, and the policy can be used anywhere a replacement policy is configured:

```bash
cargo build --release -p simpipe-cli
simpipe run mem-chase -s mem.l2.replacement=lip
```

### How the cache uses a prefetcher

A prefetcher implements one required method and one optional one:

| Method | Called when |
| --- | --- |
| `on_access(access, throttle, out)` | Every demand access of the cache. `access` carries the byte and line address, the PC, the cycle and `miss_or_tag`: true on a demand miss or on the first demand hit to a prefetched line, the usual prefetch trigger. Push the byte addresses to prefetch into `out`, nearest first. |
| `on_fill(line, ready, prefetch)` | A line arrives: a demand miss, or one of this prefetcher's requests (`prefetch`), with the cycle `ready` its data is there. Used by prefetchers that measure timeliness, such as `best_offset`. Optional. |

The cache core does the rest. It drops addresses that are already cached, sends the others through the cache's MSHRs and its 8-entry prefetch queue (which the levels below also apply to the prefetches they serve for it), counts `prefetches`, `useful_prefetches`, `late_prefetches` and `dropped_prefetches`, and inserts prefetched lines with low priority in the replacement policy.

`throttle.allows()` is the accuracy feedback that the `next_line` prefetcher follows (with `prefetch_throttle = true`). Call it once per trigger if your prefetcher should back off when its prefetches go unused.

The builder receives the parameters of the configuration's table through `Params`, which checks types and ranges and reports unknown keys, so a bad configuration fails with a clear message before the run.

### Worked example: an adjacent-line prefetcher

An adjacent-line prefetcher treats lines as aligned pairs (or groups of `group` lines) and, on a miss, fetches the rest of the group. It is about as simple as a prefetcher gets, which makes it a good template. Create `src_rs/simpipe-core/src/mem/prefetch/adjacent.rs`:

```rust
//! Adjacent-line prefetcher: on a demand miss, fetch the other lines of the
//! aligned group of `group` lines that holds the missed line.

use super::{Access, Geometry, Params, PrefetchPolicy, Throttle};
use crate::types::Addr;

#[derive(Clone)]
pub struct Adjacent {
    group: u64,
}

pub fn build(p: &Params, _: &Geometry) -> Result<Box<dyn PrefetchPolicy>, String> {
    p.only(&["group"])?;
    let group = p.int("group", 2, 2, 64)?;
    if !group.is_power_of_two() {
        return Err(format!("group must be a power of two (got {group})"));
    }
    Ok(Box::new(Adjacent { group: group as u64 }))
}

impl PrefetchPolicy for Adjacent {
    fn on_access(&mut self, a: &Access, _: &mut Throttle, out: &mut Vec<Addr>) {
        if !a.miss_or_tag {
            return;
        }
        let first = a.line & !(self.group - 1);
        let lines = (first..first + self.group).filter(|&l| l != a.line);
        out.extend(lines.map(|l| l * a.line_bytes as u64));
    }
}
```

Register it with one line in the `prefetchers!` list of `mem/prefetch/mod.rs`; the list gives the description and the parameters with their defaults, which the GUI's configuration editor uses:

```rust
prefetchers! {
    // ... the built-in prefetchers ...
    adjacent => ("Adjacent line: the rest of the aligned group of `group` lines on a miss.", [("group", 2)]),
}
```

Then use it:

```bash
simpipe run mem-stream -s 'mem.l2.prefetcher={"kind":"adjacent","group":4}'
```

A wrong parameter is caught at start-up. For example, `group = 3` gives `mem.l2.prefetcher.group must be a power of two (got 3)`.

### Testing a plug-in

A plug-in that compiles isn't yet a plug-in that works. Test it first on a short access sequence whose outcome you can predict exactly, then inside a cache. The tests next to the built-in plug-ins show the pattern. For LIP, a loop over 1.5 times the capacity of one set separates it clearly from LRU:

```rust
#[test]
fn lip_keeps_part_of_a_loop_larger_than_the_cache() {
    use crate::mem::{AccessKind, CacheConfig, DramConfig, MemSystem, Replacement};
    let run = |policy: &str| {
        let mut m = MemSystem::new(DramConfig::default());
        let c = m.add_cache(
            CacheConfig { size_kb: 1, assoc: 16, replacement: Replacement::from_name(policy), ..Default::default() },
            None,
        );
        let mut t = 0;
        for _ in 0..50 {
            for line in 0..24u64 {
                t = m.access(c, line * 64, AccessKind::Read, 0, t);
            }
        }
        m.caches[c].stats.hits
    };
    assert_eq!(run("lru"), 0);
    assert!(run("lip") > 50 * 12);
}
```

Run it with `cargo test --release -p simpipe-core lip`. Before relying on a new policy in a study, compare it with a built-in one on a few programs with `simpipe sweep`, for example `simpipe sweep mem-chase coremark --param mem.l2.replacement=lru,lip`.

### Performance

The policy is called through a trait object on every access of its cache. That costs a few nanoseconds, against the tens of nanoseconds of an access in the core. Keep the per-access work proportional to the associativity (a scan of one set, as above), and allocate all state in `build`, never per access. The built-in `lru`, `plru` and `srrip` policies run at the speed the hard-wired versions of simpipe 0.1.3 did.

## Prototype in Python first {#prototype-in-python}

A Rust plug-in is the right home for a design you'll run often, because it costs nothing at run time. While an idea is still changing, a [hardware component written in Python](python-components.html) is quicker to work with: a class with NumPy, no rebuild, and the same configuration, statistics and figures as everything else. A useful path for an accelerator looks like this:

{.steps}
1. Write it as a Python component (`hw.Accelerator` or `hw.GpuUnit`) and an architecture with a `CustomUnit` that uses it; check its results and timing with small programs.
2. Explore it with sweeps in Python (`arch.sweep`), where its cost per call matters least.
3. When the design settles, port it to Rust behind the engine's `ext::CustomUnitImpl` or `ext::GpuUnitImpl` trait, next to the built-in units in `src_rs/simpipe-core/src/ext/`, and test the two against each other: the same outputs, and the same cycles when the latency formula is the same. simpipe's own `builtin:mac_array` and the Python `MacArray` are tested exactly this way.

Python components cover custom functional units and accelerators. Branch predictors, replacement policies and prefetchers are called on every branch or access, too often for Python, so they stay Rust plug-ins as described above.
