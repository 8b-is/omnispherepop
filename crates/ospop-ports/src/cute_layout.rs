//! NVIDIA #1 (`cutile-rs` disjoint tile ownership) + #2 (`CUTLASS / CuTe` const-generic tile layout algebra).
//! Zero-float `#![no_std]` `#![forbid(unsafe_code)]` compile-time verifiable layouts & bank-free XOR swizzling.

/// Compile-time CuTe 2D layout (`M x N` with strides `(SM, SN)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CuteLayout<const M: usize, const N: usize, const SM: usize, const SN: usize>;

impl<const M: usize, const N: usize, const SM: usize, const SN: usize> CuteLayout<M, N, SM, SN> {
    pub const SIZE: usize = M * N;

    /// Exact integer coordinate-to-linear-offset mapping (`row * SM + col * SN`).
    #[inline]
    #[must_use]
    pub const fn coord_to_offset(row: usize, col: usize) -> Option<usize> {
        if row < M && col < N {
            Some(row * SM + col * SN)
        } else {
            None
        }
    }

    /// CuTe shared-memory bank-conflict-free XOR swizzle (`Swizzle<B, M, S>` equivalent).
    #[inline]
    #[must_use]
    pub const fn swizzle_xor(offset: usize, bits: u32, base: u32, shift: u32) -> usize {
        let mask = ((1usize << bits) - 1) << base;
        offset ^ ((offset >> shift) & mask)
    }

    /// Number of `(TM x TN)` tiles covering `(M x N)`.
    #[inline]
    #[must_use]
    pub const fn tile_count<const TM: usize, const TN: usize>() -> (usize, usize) {
        (M.div_ceil(TM), N.div_ceil(TN))
    }
}

/// Safe `cutile-rs`-style disjoint mutable tile splitter (`#![forbid(unsafe_code)]` race-freedom by construction).
pub fn split_disjoint_tiles_mut<T>(
    buf: &mut [T],
    tile_elems: usize,
) -> core::slice::ChunksMut<'_, T> {
    buf.chunks_mut(tile_elems.max(1))
}
