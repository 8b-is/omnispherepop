#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

extern crate alloc;

pub mod backends;
pub mod phx_wire;
pub mod usp_core;
pub mod usp_kernels;

pub use backends::{AmdDispatch, AppleDispatch, CpuDispatch, NvDispatch};
pub use phx_wire::{
    Doorbell, PhxDispatchPacket, PhxDispatchReceipt, PhxDispatchable, PhxFrame64,
    PhxThoughtFrame64, PhxUspError, PHX_SEAL_BYTE,
};
pub use usp_core::{Backend, Dispatch, KernelArg, KernelId, UnifiedSlice};
pub use usp_kernels::{dwm_project_q16, fnv1a_u32, hadamard_block_i32, ternary_gemm};
