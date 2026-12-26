//! Cache prefetchers.
//!
//! A prefetcher watches the demand accesses of one cache and proposes
//! addresses to fetch ahead of use. The cache core ([`super::cache`]) issues
//! the proposals that are not already cached, through the cache's MSHRs and
//! prefetch queue, credits prefetched lines when a demand access uses them,
//! and keeps the accuracy feedback ([`Throttle`]). A prefetcher sees:
//!
//! - [`PrefetchPolicy::on_access`]: every demand access of the cache, with
//!   whether it missed or was the first use of a prefetched line (the
//!   classic prefetch trigger); it pushes the byte addresses to prefetch;
//! - [`PrefetchPolicy::on_fill`]: a line arrives in the cache (a demand miss,
//!   or one of its own prefetches), with the cycle the data is there.
//!
//! # Adding a prefetcher
//!
//! Write a file in this directory with a type that implements
//! [`PrefetchPolicy`] and a `pub fn build(p: &Params, g: &Geometry) ->
//! Result<Box<dyn PrefetchPolicy>, String>` that reads and checks its parameters,
//! then add one line to the [`prefetchers!`] list below. Configurations name
//! it by file name: `prefetcher = { kind = "my_prefetcher", degree = 2 }`.
//! See `docs/guide/src/extending.md` for a worked example.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

pub use super::replacement::Geometry;
use crate::types::{Addr, Cycle};

/// One demand access, as a prefetcher sees it.
#[derive(Clone, Copy, Debug)]
pub struct Access {
    /// Byte address (physical).
    pub addr: Addr,
    /// Line address (`addr >> log2(line_bytes)`).
    pub line: u64,
    pub pc: Addr,
    /// Cycle of the access.
    pub now: Cycle,
    /// A demand miss, or the first demand hit to a prefetched line.
    pub miss_or_tag: bool,
    pub line_bytes: u32,
}

/// A prefetcher (see the module documentation).
pub trait PrefetchPolicy: PolicyClone + Send + Sync {
    /// Train on a demand access and push the byte addresses to prefetch,
    /// nearest first, into `out` (empty on entry). `throttle` tells whether
    /// the accuracy feedback allows a trigger now ([`Throttle::allows`]);
    /// prefetchers that do not want feedback ignore it.
    fn on_access(&mut self, a: &Access, throttle: &mut Throttle, out: &mut Vec<Addr>);

    /// The line `line` arrives at cycle `ready`; `prefetch` if it was this
    /// prefetcher's request.
    fn on_fill(&mut self, _line: u64, _ready: Cycle, _prefetch: bool) {}
}

/// Cloning of boxed prefetchers; implemented for every `Clone` prefetcher.
pub trait PolicyClone {
    fn clone_box(&self) -> Box<dyn PrefetchPolicy>;
}

impl<T: PrefetchPolicy + Clone + 'static> PolicyClone for T {
    fn clone_box(&self) -> Box<dyn PrefetchPolicy> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn PrefetchPolicy> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// A prefetcher's configured parameters (the fields of its configuration
/// table other than `kind`), with typed, checked accessors.
pub struct Params<'a> {
    kind: &'a str,
    map: &'a Map<String, Value>,
}

impl<'a> Params<'a> {
    pub fn new(kind: &'a str, map: &'a Map<String, Value>) -> Self {
        Params { kind, map }
    }

    /// Integer parameter `key` in `lo..=hi`, `default` when absent.
    pub fn int(&self, key: &str, default: u32, lo: u32, hi: u32) -> Result<u32, String> {
        let v = match self.map.get(key) {
            None => return Ok(default),
            Some(v) => v.as_u64().ok_or_else(|| format!("{key} must be a non-negative integer (got {v})"))?,
        };
        if (lo as u64..=hi as u64).contains(&v) {
            Ok(v as u32)
        } else {
            Err(format!("{key} must be in {lo}..={hi} for the {} prefetcher (got {v})", self.kind))
        }
    }

    /// Reject parameters not in `known`.
    pub fn only(&self, known: &[&str]) -> Result<(), String> {
        match self.map.keys().find(|k| !known.contains(&k.as_str())) {
            Some(k) => Err(format!(
                "unknown parameter `{k}` for the {} prefetcher (valid: {})",
                self.kind,
                if known.is_empty() { "none".to_string() } else { known.join(", ") }
            )),
            None => Ok(()),
        }
    }
}

/// The constructor of a registered prefetcher: it reads and checks its
/// parameters and builds the prefetcher for a cache of the given shape.
pub type Builder = fn(&Params, &Geometry) -> Result<Box<dyn PrefetchPolicy>, String>;

/// A registered prefetcher.
pub struct PrefetcherEntry {
    /// `kind` used in configurations.
    pub name: &'static str,
    /// One-line description.
    pub about: &'static str,
    /// Parameters with their defaults (for editors and documentation).
    pub params: &'static [(&'static str, u32)],
    pub build: Builder,
}

/// Declares the prefetcher modules and the registry in one list: each line
/// is `module => ("description", [(param, default), ...])`.
macro_rules! prefetchers {
    ($($m:ident => ($about:literal, [$(($p:literal, $d:literal)),*]),)*) => {
        $(mod $m;)*
        /// Every prefetcher, in registration order (`none` is not listed).
        pub static PREFETCHERS: &[PrefetcherEntry] = &[$(PrefetcherEntry {
            name: stringify!($m), about: $about, params: &[$(($p, $d)),*], build: $m::build,
        },)*];
    };
}

prefetchers! {
    next_line => ("Tagged next-line: the next `degree` lines on a miss or first use of a prefetched line.", [("degree", 1)]),
    stride => ("PC-indexed stride: a table of `table` entries learns each load's stride.", [("degree", 2), ("table", 64)]),
    stream => ("Stream: `streams` trackers confirm ascending or descending miss streams and run `distance` lines ahead, `degree` lines per trigger.", [("degree", 4), ("distance", 16), ("streams", 16)]),
    best_offset => ("Best-offset: learns the line offset whose prefetches would have been timely, by scoring a list of candidates.", [("degree", 1)]),
}

/// The registered prefetcher of kind `name`.
pub fn find(name: &str) -> Option<&'static PrefetcherEntry> {
    PREFETCHERS.iter().find(|p| p.name == name)
}

/// `none` and the names of every registered prefetcher.
pub fn names() -> Vec<&'static str> {
    std::iter::once("none").chain(PREFETCHERS.iter().map(|p| p.name)).collect()
}

/// Build the configured prefetcher for a cache of shape `g` (None for
/// `none`), or explain what is wrong with the configuration.
pub fn build(cfg: &Prefetcher, g: &Geometry) -> Result<Option<Box<dyn PrefetchPolicy>>, String> {
    let (kind, map) = cfg.parts();
    if kind == "none" {
        return Ok(None);
    }
    let e = find(&kind).ok_or_else(|| format!("unknown prefetcher kind `{kind}` (valid: {})", names().join(", ")))?;
    (e.build)(&Params::new(&kind, &map), g).map(Some)
}

/// Accuracy feedback (a light form of feedback-directed prefetching): every
/// [`Throttle::WINDOW`] prefetches, below 25% used the triggers allowed drop
/// to every 4th, then every 16th; above 50% they step back up.
#[derive(Clone, Debug)]
pub struct Throttle {
    enabled: bool,
    issued: u32,
    used: u32,
    /// 2 = every trigger, 1 = every 4th, 0 = every 16th.
    level: u8,
    tick: u32,
}

impl Throttle {
    /// Prefetches per accuracy window.
    pub const WINDOW: u32 = 256;

    pub fn new(enabled: bool) -> Self {
        Throttle { enabled, issued: 0, used: 0, level: 2, tick: 0 }
    }

    /// A prefetch was issued.
    #[inline]
    pub fn issued(&mut self) {
        self.issued += 1;
        if self.issued >= Self::WINDOW {
            let acc = self.used as f64 / self.issued.max(1) as f64;
            if acc < 0.25 {
                self.level = self.level.saturating_sub(1);
            } else if acc > 0.5 {
                self.level = (self.level + 1).min(2);
            }
            (self.issued, self.used) = (0, 0);
        }
    }

    /// A prefetched line was used.
    #[inline]
    pub fn used(&mut self) {
        self.used += 1;
    }

    /// Whether a prefetch trigger may issue now (counts the trigger).
    #[inline]
    pub fn allows(&mut self) -> bool {
        if !self.enabled {
            return true;
        }
        self.tick = self.tick.wrapping_add(1);
        match self.level {
            2 => true,
            1 => self.tick.is_multiple_of(4),
            _ => self.tick.is_multiple_of(16),
        }
    }
}

/// The prefetcher of a cache level, as configured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prefetcher {
    None,
    /// Tagged next-line prefetcher: prefetch the next `degree` lines on a
    /// demand miss or on the first demand hit to a prefetched line.
    NextLine {
        degree: u32,
    },
    /// PC-indexed stride prefetcher.
    Stride {
        degree: u32,
        table: u32,
    },
    /// Stream prefetcher: `streams` trackers, `degree` prefetches per
    /// trigger, running up to `distance` lines ahead of the demand stream.
    Stream {
        degree: u32,
        distance: u32,
        streams: u32,
    },
    /// Best-offset prefetcher: prefetches `degree` lines at multiples of
    /// the learned offset.
    BestOffset {
        degree: u32,
    },
    /// Another prefetcher of the registry: its kind and parameters.
    Other {
        kind: String,
        params: BTreeMap<String, Value>,
    },
}

/// Mirror of the built-in variants, for serde.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
enum Builtin {
    None,
    NextLine { degree: u32 },
    Stride { degree: u32, table: u32 },
    Stream { degree: u32, distance: u32, streams: u32 },
    BestOffset { degree: u32 },
}

const BUILTIN: &[&str] = &["none", "next_line", "stride", "stream", "best_offset"];

impl Prefetcher {
    /// The `kind` and the other fields, as in a configuration file.
    pub fn parts(&self) -> (String, Map<String, Value>) {
        let mut m = match serde_json::to_value(self) {
            Ok(Value::Object(m)) => m,
            _ => Map::new(),
        };
        let kind = m.remove("kind").and_then(|k| k.as_str().map(str::to_string)).unwrap_or_default();
        (kind, m)
    }

    /// The configuration's `kind`.
    pub fn kind(&self) -> String {
        self.parts().0
    }
}

impl Serialize for Prefetcher {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let b = match self {
            Prefetcher::None => Builtin::None,
            Prefetcher::NextLine { degree } => Builtin::NextLine { degree: *degree },
            Prefetcher::Stride { degree, table } => Builtin::Stride { degree: *degree, table: *table },
            Prefetcher::Stream { degree, distance, streams } => {
                Builtin::Stream { degree: *degree, distance: *distance, streams: *streams }
            }
            Prefetcher::BestOffset { degree } => Builtin::BestOffset { degree: *degree },
            Prefetcher::Other { kind, params } => {
                let mut m = Map::new();
                m.insert("kind".into(), Value::String(kind.clone()));
                for (k, v) in params {
                    m.insert(k.clone(), v.clone());
                }
                return m.serialize(s);
            }
        };
        b.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Prefetcher {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let v = Value::deserialize(d)?;
        let kind = v
            .get("kind")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| D::Error::custom("prefetcher needs a `kind`"))?;
        let kind = kind.as_str();
        if !BUILTIN.contains(&kind) {
            let mut params: BTreeMap<String, Value> = match v {
                Value::Object(m) => m.into_iter().collect(),
                _ => BTreeMap::new(),
            };
            let kind = params.remove("kind").and_then(|k| k.as_str().map(str::to_string)).unwrap_or_default();
            return Ok(Prefetcher::Other { kind, params });
        }
        // A parameter left out takes the kind's default.
        let mut v = v;
        if let (Some(e), Value::Object(m)) = (find(kind), &mut v) {
            for (k, d) in e.params {
                m.entry(k.to_string()).or_insert_with(|| Value::from(*d));
            }
        }
        Ok(match serde_json::from_value::<Builtin>(v).map_err(D::Error::custom)? {
            Builtin::None => Prefetcher::None,
            Builtin::NextLine { degree } => Prefetcher::NextLine { degree },
            Builtin::Stride { degree, table } => Prefetcher::Stride { degree, table },
            Builtin::Stream { degree, distance, streams } => Prefetcher::Stream { degree, distance, streams },
            Builtin::BestOffset { degree } => Prefetcher::BestOffset { degree },
        })
    }
}

/// Before `path` is set in a configuration tree (`-s`): the prefetcher
/// whose `kind` it sets, if any, as a JSON pointer.
pub fn kind_target(path: &str) -> Option<String> {
    let parent = path.strip_suffix(".kind")?;
    (parent == "prefetcher" || parent.ends_with(".prefetcher")).then(|| format!("/{}", parent.replace('.', "/")))
}

/// Whether the dotted `path` sets a prefetcher's `kind` or a whole
/// prefetcher object. In a list of overrides these go first (see
/// [`kind_first`]), so the other keys of that prefetcher set in the same
/// list apply to the new kind.
pub fn sets_kind(path: &str) -> bool {
    let path = path.trim();
    kind_target(path).is_some() || path == "prefetcher" || path.ends_with(".prefetcher")
}

/// Order a list of overrides (`key(item)` gives each one's dotted path) so
/// that those setting a prefetcher's kind ([`sets_kind`]) come first; the
/// order is otherwise kept. A kind change resets that prefetcher to the
/// new kind's defaults, so a parameter set in the same list applies to the
/// new kind wherever it appears in the list.
pub fn kind_first<T>(items: &mut [T], key: impl Fn(&T) -> &str) {
    items.sort_by_key(|it| !sets_kind(key(it)));
}

/// After a prefetcher's `kind` was set by dotted path (see
/// [`kind_target`]): if the kind changed, the old kind's parameters go and
/// the object takes the new kind's defaults, which later keys may then set.
/// (A whole prefetcher object set at once keeps its fields: a misspelt one
/// is an error.)
pub fn after_kind_set(root: &mut Value, pointer: &str, old_kind: Option<&str>) {
    let Some(Value::Object(m)) = root.pointer_mut(pointer) else { return };
    let Some(kind) = m.get("kind").and_then(Value::as_str).map(str::to_string) else { return };
    if Some(kind.as_str()) != old_kind {
        m.retain(|k, _| k == "kind");
        if let Some(e) = find(&kind) {
            for (k, d) in e.params {
                m.insert((*k).to_string(), Value::from(*d));
            }
        }
    }
}

/// When a configuration file's tree `src` is merged over `dst` under
/// `key`: whether `src` is a prefetcher of another kind, which then
/// replaces `dst` (its parameters left out take the new kind's defaults)
/// instead of being merged key by key into the old kind's parameters.
pub fn replaces_on_merge(key: &str, dst: &Value, src: &Value) -> bool {
    key == "prefetcher"
        && matches!(src.get("kind"), Some(Value::String(k)) if dst.get("kind").and_then(Value::as_str) != Some(k))
}

/// The error for a dotted-path key `name` that the prefetcher object `m`
/// (of its `kind`) does not have, naming the parameters it has.
pub fn unknown_param(path: &str, name: &str, m: &Map<String, Value>) -> String {
    let kind = m.get("kind").and_then(Value::as_str).unwrap_or("?");
    let params: Vec<&str> = m.keys().map(String::as_str).filter(|k| *k != "kind").collect();
    format!(
        "`{path}`: the `{kind}` prefetcher has no parameter `{name}` ({})",
        if params.is_empty() { "it has none".to_string() } else { format!("its parameters: {}", params.join(", ")) }
    )
}

/// The default configuration of the prefetcher `kind` (registry defaults).
pub fn default_of(kind: &str) -> Option<Prefetcher> {
    if kind == "none" {
        return Some(Prefetcher::None);
    }
    let e = find(kind)?;
    let mut m = Map::new();
    m.insert("kind".into(), Value::String(kind.into()));
    for (k, d) in e.params {
        m.insert((*k).into(), Value::from(*d));
    }
    serde_json::from_value(Value::Object(m)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prefetcher's kind changes by dotted path, its old parameters
    /// dropped and the new kind's defaulted (setting the same kind keeps
    /// them); an object may leave parameters out.
    #[test]
    fn the_kind_changes_by_dotted_path() {
        let mut cfg = crate::config::preset("ooo-medium").unwrap();
        for kind in ["next_line", "stride", "best_offset", "none", "stream", "next_line"] {
            cfg.set("mem.l1d.prefetcher.kind", kind).unwrap_or_else(|e| panic!("{kind}: {e}"));
            assert_eq!(cfg.mem.l1d.prefetcher, default_of(kind).unwrap(), "{kind}");
        }
        cfg.set("mem.l1d.prefetcher.degree", "3").unwrap();
        cfg.set("mem.l1d.prefetcher.kind", "next_line").unwrap();
        assert_eq!(cfg.mem.l1d.prefetcher, Prefetcher::NextLine { degree: 3 }, "the same kind keeps its parameters");
        cfg.set("mem.l1d.prefetcher", r#"{"kind":"stream","degree":8}"#).unwrap();
        let Prefetcher::Stream { degree, distance, .. } = cfg.mem.l1d.prefetcher.clone() else { panic!("stream") };
        let Some(Prefetcher::Stream { distance: d, .. }) = default_of("stream") else { panic!("stream") };
        assert_eq!((degree, distance), (8, d));
        // A misspelt parameter is still an error.
        assert!(cfg.set("mem.l1d.prefetcher", r#"{"kind":"stream","degre":8}"#).is_err());
    }

    /// In a list of overrides a prefetcher's kind applies first, so its
    /// other keys apply to the new kind in either order; a key the new kind
    /// lacks is an error naming its parameters.
    #[test]
    fn a_kind_in_a_list_of_overrides_applies_first() {
        let base = crate::config::preset("ooo-medium").unwrap();
        let (deg, kind) = (("mem.l1d.prefetcher.degree", "8"), ("mem.l1d.prefetcher.kind", "next_line"));
        for list in [[deg, kind], [kind, deg]] {
            let mut cfg = base.clone();
            cfg.set_all(&list).unwrap();
            assert_eq!(cfg.mem.l1d.prefetcher, Prefetcher::NextLine { degree: 8 }, "{list:?}");
        }
        // A whole prefetcher object also goes first.
        let mut cfg = base.clone();
        cfg.set_all(&[("mem.l1d.prefetcher.degree", "5"), ("mem.l1d.prefetcher", r#"{"kind":"stream"}"#)]).unwrap();
        assert!(matches!(cfg.mem.l1d.prefetcher, Prefetcher::Stream { degree: 5, .. }), "{:?}", cfg.mem.l1d.prefetcher);
        let e = base.clone().set_all(&[("mem.l1d.prefetcher.table", "128"), kind]).unwrap_err().to_string();
        assert!(e.contains("the `next_line` prefetcher has no parameter `table` (its parameters: degree)"), "{e}");
        // The order of the other keys is kept.
        let mut cfg = base.clone();
        cfg.set_all(&[("ooo.rob_size", "100"), ("ooo.rob_size", "120")]).unwrap();
        assert_eq!(cfg.ooo.rob_size, 120);
    }

    /// A configuration file whose prefetcher has another kind than the
    /// preset's replaces the preset's prefetcher (the parameters it leaves
    /// out take the new kind's defaults) instead of merging into it.
    #[test]
    fn a_file_may_change_the_kind() {
        let Some(Prefetcher::Stream { distance, streams, .. }) = default_of("stream") else { panic!("stream") };
        for (text, want) in [
            (r#"{"mem":{"l1d":{"prefetcher":{"kind":"stream"}}}}"#, default_of("stream").unwrap()),
            (
                r#"{"mem":{"l1d":{"prefetcher":{"kind":"stream","degree":6}}}}"#,
                Prefetcher::Stream { degree: 6, distance, streams },
            ),
            (r#"{"mem":{"l1d":{"prefetcher":{"degree":3}}}}"#, {
                let Prefetcher::Stride { table, .. } = crate::config::preset("ooo-medium").unwrap().mem.l1d.prefetcher
                else {
                    panic!("the preset has a stride prefetcher")
                };
                Prefetcher::Stride { degree: 3, table }
            }),
        ] {
            let cfg = crate::config::SimConfig::from_partial(serde_json::from_str(text).unwrap()).unwrap();
            assert_eq!(cfg.mem.l1d.prefetcher, want, "{text}");
        }
        let e = crate::config::SimConfig::from_partial(
            serde_json::from_str(r#"{"mem":{"l1d":{"prefetcher":{"kind":"stream","table":6}}}}"#).unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("table"), "a key the new kind lacks is an error: {e}");
        // The same for a GPU configuration, and by dotted path on a GPU.
        let g = crate::gpu::GpuConfig::from_partial_over(
            serde_json::from_str(r#"{"l1":{"prefetcher":{"kind":"stride","degree":2}}}"#).unwrap(),
            "edu-small",
        )
        .unwrap();
        assert!(matches!(g.l1.prefetcher, Prefetcher::Stride { degree: 2, .. }), "{:?}", g.l1.prefetcher);
        let g = crate::hetero::apply_gpu_sets(
            crate::gpu::preset("edu-small").unwrap(),
            &["l1.prefetcher.degree=3".into(), "l1.prefetcher.kind=stride".into()],
        )
        .unwrap();
        assert!(matches!(g.l1.prefetcher, Prefetcher::Stride { degree: 3, .. }), "{:?}", g.l1.prefetcher);
    }

    #[test]
    fn configurations_round_trip_and_build() {
        let g = Geometry { sets: 64, ways: 8, line_bytes: 64 };
        for k in names() {
            let c = default_of(k).unwrap_or_else(|| panic!("{k}"));
            if BUILTIN.contains(&k) {
                assert!(!matches!(c, Prefetcher::Other { .. }), "{k} has no enum variant");
            }
            let j = serde_json::to_string(&c).unwrap();
            assert_eq!(serde_json::from_str::<Prefetcher>(&j).unwrap(), c, "{j}");
            assert_eq!(c.kind(), k);
            assert_eq!(build(&c, &g).unwrap().is_some(), k != "none");
        }
        let other: Prefetcher = serde_json::from_str(r#"{"kind":"mine","depth":3}"#).unwrap();
        assert_eq!(
            other,
            Prefetcher::Other { kind: "mine".into(), params: [("depth".to_string(), Value::from(3))].into() }
        );
        let back: Value = serde_json::to_value(&other).unwrap();
        assert_eq!(back, serde_json::json!({"kind": "mine", "depth": 3}));
        assert!(build(&other, &g).err().unwrap().contains("unknown prefetcher kind `mine`"));
        // Built-in kinds reject unknown fields and default the missing ones.
        assert!(serde_json::from_str::<Prefetcher>(r#"{"kind":"stride","degree":2,"depth":1}"#).is_err());
        let Prefetcher::Stride { table, .. } = serde_json::from_str(r#"{"kind":"stride","degree":2}"#).unwrap() else {
            panic!("a stride prefetcher")
        };
        let Some(Prefetcher::Stride { table: want, .. }) = default_of("stride") else { panic!("stride") };
        assert_eq!(table, want);
        let bad = Prefetcher::Stream { degree: 0, distance: 16, streams: 4 };
        assert!(build(&bad, &g).err().unwrap().contains("degree must be in"));
    }

    #[test]
    fn throttle_steps_down_and_up() {
        let mut t = Throttle::new(true);
        for _ in 0..Throttle::WINDOW {
            t.issued();
        }
        assert_eq!((0..16).filter(|_| t.allows()).count(), 4);
        for _ in 0..Throttle::WINDOW {
            t.used();
            t.issued();
        }
        assert_eq!((0..16).filter(|_| t.allows()).count(), 16);
        let mut off = Throttle::new(false);
        for _ in 0..4 * Throttle::WINDOW {
            off.issued();
        }
        assert!((0..16).all(|_| off.allows()));
    }
}
