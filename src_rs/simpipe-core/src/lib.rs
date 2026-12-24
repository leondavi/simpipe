//! # simpipe-core
//!
//! A fast, flexible and accurate CPU/GPU micro-architecture simulation engine.
//!
//! * **Functional-first** ISA frontends ([`isa`]) execute real programs
//!   (RISC-V RV64GC, x86-64, legacy gem5 traces) and emit a stream of
//!   correct-path [`types::MicroOp`]s.
//! * **Timing models** ([`cpu`]) — a multithreaded in-order pipeline (the
//!   original simpipe design) and a detailed out-of-order core — consume that
//!   stream together with a memory hierarchy ([`mem`]) and branch predictors
//!   ([`bpred`]).
//! * A **SIMT GPU** model ([`gpu`]) with its own open ISA for GPU research.
//! * [`sim`] ties everything together behind a small facade used by the CLI,
//!   the Python bindings and the GUI.

pub mod bpred;
pub mod config;
pub mod cpu;
pub mod examples;
pub mod gpu;
pub mod isa;
pub mod loader;
pub mod mem;
pub mod meta;
pub mod par;
pub mod pipeview;
pub mod sim;
pub mod stats;
pub mod syscall;
pub mod trace;
pub mod types;

pub use types::*;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
