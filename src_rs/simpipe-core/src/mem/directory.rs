//! The entry store of a bounded coherence directory (a sparse directory, or
//! snoop filter): `mem.coherence.directory_entries` entries in sets of
//! `directory_assoc` ways, indexed by line address modulo the number of
//! sets. With the line interleaving of the L3 slices, that is the same as
//! giving every home slice an equal share of the entries.
//!
//! The coherence state itself stays in the directory's map (see
//! [`super::coherence`]); this structure decides which lines may have an
//! entry. A line that needs one in a full set takes the place of a victim:
//! the least recently used entry that tracks no cached copy if there is
//! one, else the least recently used entry with no transaction in progress,
//! else the least recently used one. The directory then invalidates the
//! copies the victim tracked (back-invalidation).

/// Set-associative tags of a bounded directory, with LRU replacement.
#[derive(Clone)]
pub(super) struct DirTags {
    sets: u64,
    ways: usize,
    /// Line address + 1 of each way (0: empty), set by set.
    tags: Vec<u64>,
    /// Last use of each way (larger is more recent).
    stamp: Vec<u64>,
    clock: u64,
    used: usize,
    /// Most entries in use at once.
    pub peak: usize,
}

impl DirTags {
    /// `entries` entries in sets of `assoc` ways (`entries` is a multiple of
    /// `assoc`; both are checked by the configuration).
    pub fn new(entries: u32, assoc: u32) -> Self {
        let ways = assoc.clamp(1, entries.max(1)) as usize;
        let sets = (entries.max(1) as usize / ways).max(1);
        DirTags {
            sets: sets as u64,
            ways,
            tags: vec![0; sets * ways],
            stamp: vec![0; sets * ways],
            clock: 0,
            used: 0,
            peak: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.tags.len()
    }

    /// Entries in use.
    pub fn used(&self) -> usize {
        self.used
    }

    fn set(&self, line: u64) -> usize {
        (line % self.sets) as usize * self.ways
    }

    /// Whether `line` has an entry.
    #[cfg(test)]
    pub fn contains(&self, line: u64) -> bool {
        let b = self.set(line);
        self.tags[b..b + self.ways].contains(&(line + 1))
    }

    /// Give `line` an entry and mark it most recently used. `rank(l)` is the
    /// cost of evicting the entry of line `l` (0: it tracks no copy, 1: it
    /// does, 2: its line has a transaction in progress); the victim is the
    /// least recently used entry of the lowest rank. Returns the line whose
    /// entry was taken, if the set was full.
    pub fn insert(&mut self, line: u64, rank: impl Fn(u64) -> u8) -> Option<u64> {
        self.clock += 1;
        let b = self.set(line);
        let tag = line + 1;
        if let Some(w) = self.tags[b..b + self.ways].iter().position(|&t| t == tag) {
            self.stamp[b + w] = self.clock;
            return None;
        }
        let (w, victim) = match self.tags[b..b + self.ways].iter().position(|&t| t == 0) {
            Some(w) => {
                self.used += 1;
                self.peak = self.peak.max(self.used);
                (w, None)
            }
            None => {
                let w = (0..self.ways)
                    .min_by_key(|&w| (rank(self.tags[b + w] - 1), self.stamp[b + w]))
                    .expect("at least one way");
                (w, Some(self.tags[b + w] - 1))
            }
        };
        self.tags[b + w] = tag;
        self.stamp[b + w] = self.clock;
        victim
    }

    /// Free the entry of `line`, if it has one.
    pub fn remove(&mut self, line: u64) {
        let b = self.set(line);
        if let Some(w) = self.tags[b..b + self.ways].iter().position(|&t| t == line + 1) {
            self.tags[b + w] = 0;
            self.used -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_victims_prefer_idle_entries() {
        let mut d = DirTags::new(8, 4);
        // Lines 0, 2, 4, 6 share set 0 of two sets.
        for l in [0, 2, 4, 6] {
            assert_eq!(d.insert(l, |_| 1), None);
        }
        assert_eq!((d.used(), d.peak), (4, 4));
        // Touch 0: 2 is now the least recently used.
        assert_eq!(d.insert(0, |_| 1), None);
        assert_eq!(d.insert(8, |_| 1), Some(2));
        // An idle entry goes first, even if recently used.
        assert_eq!(d.insert(10, |l| u8::from(l != 8)), Some(8));
        assert!(d.contains(10) && !d.contains(8) && d.contains(0));
        // A busy entry goes last: 4 is the least recently used, then 6.
        assert_eq!(d.insert(14, |l| if l == 4 { 2 } else { 1 }), Some(6));
        d.remove(10);
        assert_eq!(d.used(), 3);
        assert_eq!(d.insert(12, |_| 1), None);
        // The other set is untouched.
        assert_eq!(d.insert(1, |_| 1), None);
        assert_eq!(d.capacity(), 8);
    }
}
