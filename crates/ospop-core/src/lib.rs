#![forbid(unsafe_code)]
//! Omnispherepop reference primitives: trits, PTQ, Hadamard pre-rotation, 1.58b delta safetensors, ultragraphs, snapshots.
pub mod anyrate;
pub mod delta;
pub mod dwm;
pub mod graph;
pub mod hadamard;
pub mod loopkit;
pub mod pqm;
pub mod quantize;
pub mod safetensors;
pub mod snapshot;
pub mod ternary;

pub use ternary::Trit;
pub mod ultragraph;
