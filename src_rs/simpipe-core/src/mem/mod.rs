//! Memory: functional guest memory and the timing memory hierarchy.
pub mod cache;
mod calendar;
pub mod coherence;
mod directory;
pub mod dram;
pub mod dram_presets;
#[cfg(test)]
mod dram_ref;
pub mod guest;
pub mod noc;
mod occupancy;
pub mod prefetch;
pub mod replacement;
pub mod xbar;

pub use cache::{
    AccessKind, Cache, CacheConfig, CacheStats, Inclusion, MemSystem, PhysAlloc, Prefetcher, Replacement, WriteMiss,
};
pub use dram::{Dram, DramConfig, DramMapping, DramScheduler, DramStats, PagePolicy};
pub use dram_presets::{DRAM_PRESETS, DRAM_PRESET_NAMES};
pub use guest::{GuestMemory, MemFault};
pub use xbar::{Crossbar, XbarConfig, XbarStats};
