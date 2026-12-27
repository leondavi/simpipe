//! # simpipe-core
//!
//! A fast, flexible and accurate CPU/GPU micro-architecture simulation engine.
//!
//! * **Functional-first** ISA frontends ([`isa`]) execute unmodified programs
//!   (RISC-V RV64GC, x86-64, legacy gem5 traces) and emit a stream of
//!   correct-path [`types::MicroOp`]s.
//! * **Timing models** ([`cpu`]) — a multithreaded in-order pipeline (the
//!   original simpipe design) and a detailed out-of-order core — consume that
//!   stream together with a memory hierarchy ([`mem`]) and branch predictors
//!   ([`bpred`]).
//! * A **SIMT GPU** model ([`gpu`]) with its own open ISA for GPU research.
//! * [`sim`] ties everything together behind a small facade used by the CLI,
//!   the Python bindings and the GUI.

pub mod archlib;
pub mod bbv;
pub mod bpred;
pub mod checkpoint;
pub mod config;
pub mod cores;
pub mod cpu;
pub mod energy;
pub mod examples;
pub mod ext;
pub mod figure;
pub mod gpu;
pub mod guest_time;
pub mod guestfs;
pub mod hetero;
pub mod hostpath;
pub mod isa;
pub mod legacy;
pub mod loader;
pub mod mem;
pub mod meta;
pub mod multicore;
pub mod opencl_env;
pub mod pace;
pub mod par;
pub mod pipeview;
pub mod pymode;
pub mod sim;
pub mod simpoint;
pub mod stats;
pub mod syscall;
pub mod thread_stats;
pub mod threads;
pub mod trace;
pub mod types;

pub use types::*;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
