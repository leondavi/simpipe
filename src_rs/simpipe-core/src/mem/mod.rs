//! Memory: functional guest memory and the timing memory hierarchy.
pub mod cache;
pub mod guest;

pub use cache::{
    AccessKind, Cache, CacheConfig, CacheStats, Dram, DramConfig, DramStats, MemSystem, Prefetcher, Replacement,
    WriteMiss,
};
pub use guest::GuestMemory;
