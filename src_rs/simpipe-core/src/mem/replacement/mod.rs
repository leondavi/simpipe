//! Cache replacement policies.
//!
//! A policy decides which way of a full set a new line replaces. The cache
//! core ([`super::cache`]) owns the tags, the dirty bits and the choice of an
//! invalid way when the set has one; a policy owns its own per-line state
//! (recency stamps, re-reference predictions, signatures) and is told about
//! every event that changes it:
//!
//! - [`ReplacementPolicy::on_hit`]: a demand access found the line (hits by
//!   write-backs and by an upper level's prefetches are not reported, so
//!   they do not promote the line);
//! - [`ReplacementPolicy::on_fill`]: a line was installed in a way;
//! - [`ReplacementPolicy::victim`]: choose the way to replace in a set whose
//!   ways are all valid;
//! - [`ReplacementPolicy::on_miss`]: a demand access missed in a set (the
//!   cost a policy may learn from; optional);
//! - [`ReplacementPolicy::on_evict`]: a valid line leaves the cache (it was
//!   replaced, back-invalidated by an inclusive level below, or moved to an
//!   upper level by an exclusive one).
//!
//! # Adding a policy
//!
//! Write a file in this directory with a type that implements
//! [`ReplacementPolicy`] and a `pub fn build(g: &Geometry) -> Box<dyn
//! ReplacementPolicy>`, then add one line to the [`policies!`] list below.
//! The file name is the name used in configurations (`replacement =
//! "my_policy"`). See `docs/guide/src/extending.md` for a worked example.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::Addr;

/// The shape of the cache a policy serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub sets: usize,
    pub ways: usize,
    pub line_bytes: u32,
}

impl Geometry {
    /// Index of `(set, way)` in a flat per-line array of `sets x ways`.
    #[inline(always)]
    pub fn idx(&self, set: usize, way: usize) -> usize {
        set * self.ways + way
    }

    /// Number of lines.
    pub fn lines(&self) -> usize {
        self.sets * self.ways
    }
}

/// What caused a hit or a fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineAccess {
    /// Line address (byte address >> log2(line size)).
    pub line: u64,
    /// PC of the instruction behind the request: for a victim moving into an
    /// exclusive level, the PC that first brought the line in; 0 when
    /// unknown (dirty write-backs).
    pub pc: Addr,
    /// The fill is this cache's own prefetch.
    pub prefetch: bool,
    /// The fill is a line written back, or a victim, from an upper level.
    pub writeback: bool,
}

/// A replacement policy (see the module documentation).
pub trait ReplacementPolicy: PolicyClone + Send + Sync {
    /// A demand access hit `way` of `set`.
    fn on_hit(&mut self, set: usize, way: usize, a: &LineAccess);
    /// A line was installed in `way` of `set`.
    fn on_fill(&mut self, set: usize, way: usize, a: &LineAccess);
    /// The way of `set` to replace; every way holds a valid line.
    fn victim(&mut self, set: usize, a: &LineAccess) -> usize;
    /// The valid line in `way` of `set` leaves the cache.
    fn on_evict(&mut self, _set: usize, _way: usize) {}
    /// A demand access missed in `set` (before any fill: at an exclusive
    /// level a miss fills only the level above). Upper-level prefetch
    /// requests and this cache's own prefetches are not reported.
    fn on_miss(&mut self, _set: usize, _a: &LineAccess) {}
}

/// Cloning of boxed policies (caches are cloned, for example to keep a warm
/// GPU memory system between launches). Implemented for every `Clone` policy.
pub trait PolicyClone {
    fn clone_box(&self) -> Box<dyn ReplacementPolicy>;
}

impl<T: ReplacementPolicy + Clone + 'static> PolicyClone for T {
    fn clone_box(&self) -> Box<dyn ReplacementPolicy> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn ReplacementPolicy> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// A registered policy.
pub struct PolicyEntry {
    /// Name used in configurations.
    pub name: &'static str,
    /// One-line description (shown by the GUI and the documentation).
    pub about: &'static str,
    pub build: fn(&Geometry) -> Box<dyn ReplacementPolicy>,
}

/// Declares the policy modules and the registry in one list: each line is
/// `module => "description"`, and the module provides `build`.
macro_rules! policies {
    ($($m:ident => $about:literal,)*) => {
        $(mod $m;)*
        /// Every policy, in registration order.
        pub static POLICIES: &[PolicyEntry] = &[$(PolicyEntry { name: stringify!($m), about: $about, build: $m::build },)*];
    };
}

policies! {
    lru => "Least recently used.",
    plru => "Tree pseudo-LRU (LRU when the associativity is not a power of two).",
    srrip => "Static re-reference interval prediction, 2-bit RRPV.",
    random => "Random way (deterministic pseudo-random sequence).",
    drrip => "Dynamic RRIP: set dueling between SRRIP and bimodal RRIP insertion.",
    ship => "Signature-based hit prediction: PC signatures choose the RRIP insertion.",
}

/// The registered policy called `name`.
pub fn find(name: &str) -> Option<&'static PolicyEntry> {
    POLICIES.iter().find(|p| p.name == name)
}

/// Names of every registered policy.
pub fn names() -> Vec<&'static str> {
    POLICIES.iter().map(|p| p.name).collect()
}

/// Build the policy `name` for a cache of shape `g`.
///
/// # Panics
/// If no policy has that name; configurations are validated first.
pub fn build(name: &str, g: &Geometry) -> Box<dyn ReplacementPolicy> {
    match find(name) {
        Some(p) => (p.build)(g),
        None => panic!("unknown replacement policy `{name}` (valid: {})", names().join(", ")),
    }
}

/// The replacement policy of a cache level, as configured: one of the
/// built-in policies or the name of another registered one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Replacement {
    Lru,
    /// Tree pseudo-LRU (assoc must be a power of two; falls back to LRU otherwise).
    Plru,
    /// Static re-reference interval prediction (2-bit RRPV).
    Srrip,
    Random,
    /// Dynamic RRIP: set dueling between SRRIP and BRRIP insertion.
    Drrip,
    /// Signature-based hit predictor over RRIP (PC signatures).
    Ship,
    /// Another policy of the registry, by name.
    Other(String),
}

impl Replacement {
    /// The name used in configurations and in the registry.
    pub fn name(&self) -> &str {
        match self {
            Replacement::Lru => "lru",
            Replacement::Plru => "plru",
            Replacement::Srrip => "srrip",
            Replacement::Random => "random",
            Replacement::Drrip => "drrip",
            Replacement::Ship => "ship",
            Replacement::Other(s) => s,
        }
    }

    /// Parse a configuration name (unknown names become `Other` and are
    /// checked against the registry by the configuration's validation).
    pub fn from_name(s: &str) -> Replacement {
        match s {
            "lru" => Replacement::Lru,
            "plru" => Replacement::Plru,
            "srrip" => Replacement::Srrip,
            "random" => Replacement::Random,
            "drrip" => Replacement::Drrip,
            "ship" => Replacement::Ship,
            _ => Replacement::Other(s.to_string()),
        }
    }
}

impl Serialize for Replacement {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.name())
    }
}

impl<'de> Deserialize<'de> for Replacement {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        Ok(Replacement::from_name(&s))
    }
}

/// Re-reference prediction values shared by the RRIP family (2-bit RRPV).
pub(crate) mod rrip {
    /// Distant re-reference: the next victim.
    pub const DISTANT: u8 = 3;
    /// Long re-reference: the usual insertion of SRRIP.
    pub const LONG: u8 = 2;

    /// The first way of a set with a distant RRPV, ageing the set until
    /// one exists (`rrpv` is the set's slice).
    #[inline]
    pub fn victim(rrpv: &mut [u8]) -> usize {
        loop {
            if let Some(w) = rrpv.iter().position(|&r| r >= DISTANT) {
                return w;
            }
            for r in rrpv.iter_mut() {
                *r += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geo(sets: usize, ways: usize) -> Geometry {
        Geometry { sets, ways, line_bytes: 64 }
    }

    fn acc(line: u64) -> LineAccess {
        LineAccess { line, pc: 0x40, prefetch: false, writeback: false }
    }

    /// Simulate one set-associative cache with policy `name` on a sequence
    /// of (line, pc) accesses; returns the number of hits.
    pub(crate) fn hits(name: &str, g: Geometry, seq: impl Iterator<Item = (u64, u64)>) -> u64 {
        counted_hits(name, g, seq.map(|(l, pc)| (l, pc, true)))
    }

    /// Like [`hits`], counting only the hits of accesses marked `true`.
    pub(crate) fn counted_hits(name: &str, g: Geometry, seq: impl Iterator<Item = (u64, u64, bool)>) -> u64 {
        let mut p = build(name, &g);
        let mut tags = vec![u64::MAX; g.lines()];
        let mut h = 0;
        for (line, pc, count) in seq {
            let set = (line as usize) % g.sets;
            let a = LineAccess { line, pc, prefetch: false, writeback: false };
            let ways = &tags[set * g.ways..(set + 1) * g.ways];
            if let Some(w) = ways.iter().position(|&t| t == line) {
                h += count as u64;
                p.on_hit(set, w, &a);
                continue;
            }
            p.on_miss(set, &a);
            let w = match ways.iter().position(|&t| t == u64::MAX) {
                Some(w) => w,
                None => {
                    let w = p.victim(set, &a);
                    p.on_evict(set, w);
                    w
                }
            };
            tags[g.idx(set, w)] = line;
            p.on_fill(set, w, &a);
        }
        h
    }

    #[test]
    fn names_round_trip_and_registry_is_complete() {
        // The built-in policies have enum variants; added ones are `Other`.
        for name in ["lru", "plru", "srrip", "random", "drrip", "ship"] {
            assert!(find(name).is_some(), "{name} is not registered");
            assert!(!matches!(Replacement::from_name(name), Replacement::Other(_)), "{name}");
        }
        for p in POLICIES {
            let r = Replacement::from_name(p.name);
            assert_eq!(r.name(), p.name);
            let j = serde_json::to_string(&r).unwrap();
            assert_eq!(serde_json::from_str::<Replacement>(&j).unwrap(), r);
        }
        assert_eq!(Replacement::from_name("mine"), Replacement::Other("mine".into()));
        assert!(find("mine").is_none());
    }

    #[test]
    fn every_policy_picks_a_way_in_range_and_keeps_a_reused_line() {
        let g = geo(4, 8);
        for p in POLICIES {
            let mut pol = (p.build)(&g);
            for w in 0..8 {
                pol.on_fill(1, w, &acc(w as u64));
            }
            for k in 0..100u64 {
                let v = pol.victim(1, &acc(100 + k));
                assert!(v < 8, "{}: way {v}", p.name);
                pol.on_evict(1, v);
                pol.on_fill(1, v, &acc(100 + k));
            }
        }
        // A line hit between every miss survives under the recency and
        // re-reference policies.
        for name in ["lru", "plru", "srrip", "drrip", "ship"] {
            let seq = (0..4000u64).map(|i| if i % 2 == 0 { (0, 0x10) } else { (1 + i, 0x20) });
            let h = hits(name, geo(1, 8), seq);
            assert!(h >= 1990, "{name}: {h} hits");
        }
    }

    /// A cyclic loop over 1.5x the capacity: LRU and SRRIP evict every line
    /// before its reuse, while DRRIP's duel selects bimodal insertion, which
    /// keeps part of the loop resident.
    #[test]
    fn drrip_beats_lru_on_a_thrashing_loop() {
        let g = geo(64, 8);
        let lines = 64 * 8 * 3 / 2;
        let seq = || (0..40u64).flat_map(move |_| 0..lines as u64).map(|l| (l, 0x100));
        let n = 40 * lines as u64;
        let (lru, srrip, drrip) = (hits("lru", g, seq()), hits("srrip", g, seq()), hits("drrip", g, seq()));
        assert_eq!(lru, 0);
        assert!(srrip < n / 100, "srrip {srrip}");
        // The resident part is about (capacity - followers' inflow) / loop.
        assert!(drrip * 100 > n * 35, "drrip {drrip} of {n}");
    }

    /// SHiP learns that one PC streams (no reuse) while another one's lines
    /// are reused, so it inserts the stream's lines at distant priority and
    /// the working set survives the stream; under LRU the stream flushes it.
    /// Each round reads the working set twice (the second read teaches the
    /// reuse), then streams as many new lines; the hits counted are those of
    /// the first read, which must find the lines kept across the stream.
    #[test]
    fn ship_protects_a_working_set_from_a_streaming_pc() {
        let g = geo(16, 8);
        let ws = 16 * 6; // 6 of 8 ways of every set
        let seq = || {
            let mut stream = 1u64 << 30;
            (0..200u64).flat_map(move |_| {
                let mut v: Vec<(u64, u64, bool)> = (0..2 * ws).map(|i| (i % ws, 0x1000, i < ws)).collect();
                for _ in 0..ws {
                    stream += 1;
                    v.push((stream, 0x2000, false));
                }
                v
            })
        };
        let reuse = 200 * ws;
        let (lru, ship) = (counted_hits("lru", g, seq()), counted_hits("ship", g, seq()));
        assert_eq!(lru, 0);
        assert!(ship > reuse * 99 / 100, "ship {ship} of {reuse}");
    }
}
