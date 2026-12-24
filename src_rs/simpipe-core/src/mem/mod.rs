//! Memory: functional guest memory and the timing memory hierarchy.
pub mod cache;
mod calendar;
pub mod dram;
#[cfg(test)]
mod dram_ref;
pub mod guest;

pub use cache::{AccessKind, Cache, CacheConfig, CacheStats, MemSystem, PhysAlloc, Prefetcher, Replacement, WriteMiss};
pub use dram::{Dram, DramConfig, DramMapping, DramScheduler, DramStats, PagePolicy};
pub use guest::{GuestMemory, MemFault};
