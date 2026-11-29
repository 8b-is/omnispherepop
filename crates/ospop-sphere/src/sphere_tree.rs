//! Pure-functional JAX-like PyTree (`SphereMlpParams`) + exact integer
//! Hypersphere Geodesic Projection (`||row||_2 = R_q16`, `FP_OPS = 0`).

use alloc::vec;
use alloc::vec::Vec;

use ospop_ports::{isqrt_u64, splitmix64};
use phx_usp::fnv1a_u32;

use crate::Q16_ONE;

/// Pure-functional parameter container ("PyTree") for a 2-layer MLP in Q16 fixed-point.
/// Row-major HF/OSPOP layout: `w1: (hidden_dim, in_dim)`, `w2: (out_dim, hidden_dim)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SphereMlpParams {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub w1: Vec<i32>,
    pub b1: Vec<i32>,
    pub w2: Vec<i32>,
    pub b2: Vec<i32>,
}

impl SphereMlpParams {
    /// Deterministic He/Xavier integer initialization using `splitmix64` + `isqrt_u64` (`FP_OPS = 0`).
    #[must_use]
    pub fn init_deterministic(in_dim: usize, hidden_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x006C_006C_006C_006C); // 108-resonator salt
        let mut next_centered_q16 = |scale_q16: i32| -> i32 {
            s = splitmix64(s);
            // Uniform in [-32768, +32767] -> scaled by scale_q16 / 32768
            let u = ((s & 0xFFFF) as i32) - 32_768;
            (((u as i64) * (scale_q16 as i64)) >> 15) as i32
        };

        // Scale ~ 1 / sqrt(fan_in) in Q16: Q16_ONE / isqrt(fan_in)
        let s1 = (Q16_ONE as u64 / isqrt_u64(in_dim.max(1) as u64).max(1)) as i32;
        let s2 = (Q16_ONE as u64 / isqrt_u64(hidden_dim.max(1) as u64).max(1)) as i32;

        let mut w1 = Vec::with_capacity(hidden_dim * in_dim);
        for _ in 0..(hidden_dim * in_dim) {
            w1.push(next_centered_q16(s1));
        }
        let b1 = vec![0i32; hidden_dim];

        let mut w2 = Vec::with_capacity(out_dim * hidden_dim);
        for _ in 0..(out_dim * hidden_dim) {
            w2.push(next_centered_q16(s2));
        }
        let b2 = vec![0i32; out_dim];

        Self {
            in_dim,
            hidden_dim,
            out_dim,
            w1,
            b1,
            w2,
            b2,
        }
    }

    /// Total scalar parameter count across all 4 leaves of the PyTree.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }

    /// Pure-functional `jax.tree_map`: return a new `SphereMlpParams` with `f` applied to every leaf scalar.
    #[must_use]
    pub fn tree_map(&self, mut f: impl FnMut(i32) -> i32) -> Self {
        Self {
            in_dim: self.in_dim,
            hidden_dim: self.hidden_dim,
            out_dim: self.out_dim,
            w1: self.w1.iter().copied().map(&mut f).collect(),
            b1: self.b1.iter().copied().map(&mut f).collect(),
            w2: self.w2.iter().copied().map(&mut f).collect(),
            b2: self.b2.iter().copied().map(f).collect(),
        }
    }

    /// Pure-functional `jax.tree_map` over two matching PyTrees (e.g., `params - lr * grads`).
    #[must_use]
    pub fn tree_zip_map(&self, other: &Self, mut f: impl FnMut(i32, i32) -> i32) -> Self {
        debug_assert_eq!(self.w1.len(), other.w1.len());
        debug_assert_eq!(self.w2.len(), other.w2.len());
        Self {
            in_dim: self.in_dim,
            hidden_dim: self.hidden_dim,
            out_dim: self.out_dim,
            w1: self
                .w1
                .iter()
                .zip(&other.w1)
                .map(|(&a, &b)| f(a, b))
                .collect(),
            b1: self
                .b1
                .iter()
                .zip(&other.b1)
                .map(|(&a, &b)| f(a, b))
                .collect(),
            w2: self
                .w2
                .iter()
                .zip(&other.w2)
                .map(|(&a, &b)| f(a, b))
                .collect(),
            b2: self
                .b2
                .iter()
                .zip(&other.b2)
                .map(|(&a, &b)| f(a, b))
                .collect(),
        }
    }

    /// Flatten all 4 leaves into a contiguous pre-allocated buffer (`0` allocs).
    pub fn flatten_into(&self, dst: &mut [i32]) {
        let mut o = 0;
        dst[o..o + self.w1.len()].copy_from_slice(&self.w1);
        o += self.w1.len();
        dst[o..o + self.b1.len()].copy_from_slice(&self.b1);
        o += self.b1.len();
        dst[o..o + self.w2.len()].copy_from_slice(&self.w2);
        o += self.w2.len();
        dst[o..o + self.b2.len()].copy_from_slice(&self.b2);
    }

    /// Unflatten a contiguous parameter slice back into `self` in-place (`0` allocs).
    pub fn load_from_flat(&mut self, src: &[i32]) {
        let mut o = 0;
        let l1 = self.w1.len();
        self.w1.copy_from_slice(&src[o..o + l1]);
        o += l1;
        let lb1 = self.b1.len();
        self.b1.copy_from_slice(&src[o..o + lb1]);
        o += lb1;
        let l2 = self.w2.len();
        self.w2.copy_from_slice(&src[o..o + l2]);
        o += l2;
        let lb2 = self.b2.len();
        self.b2.copy_from_slice(&src[o..o + lb2]);
    }

    /// **Hypersphere Geodesic Projection ("in a sphere", `FP_OPS = 0`):**
    /// Projects every weight row of `w1` and `w2` onto the exact L2 integer hypersphere
    /// `||row||_2 == radius_q16`, preventing latent weight drift and STE gradient collapse.
    pub fn project_rows_onto_sphere_q16(&mut self, radius_q16: u32) {
        project_matrix_rows_sphere_q16(&mut self.w1, self.in_dim, radius_q16);
        project_matrix_rows_sphere_q16(&mut self.w2, self.hidden_dim, radius_q16);
    }

    /// Deterministic FNV-1a witness over all parameters (cross-architecture identical).
    #[must_use]
    pub fn witness_u32(&self) -> u32 {
        let mut buf = Vec::with_capacity(self.num_params() * 4);
        for &v in self
            .w1
            .iter()
            .chain(&self.b1)
            .chain(&self.w2)
            .chain(&self.b2)
        {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fnv1a_u32(&buf)
    }
}

/// Exact integer L2 norm of a Q16 vector, returned in Q16 (`FP_OPS = 0`).
#[inline]
#[must_use]
pub fn l2_norm_q16(vec_q16: &[i32]) -> u64 {
    let mut sum_sq: u128 = 0;
    for &v in vec_q16 {
        let a = v.unsigned_abs() as u128;
        sum_sq += a * a;
    }
    // sum_sq is in Q32; sqrt(sum_sq) is in Q16. Clamp to u64 if needed.
    if sum_sq <= u64::MAX as u128 {
        isqrt_u64(sum_sq as u64)
    } else {
        // Shift right by 16 (down to Q16), take isqrt, shift left by 8
        isqrt_u64((sum_sq >> 16).min(u64::MAX as u128) as u64) << 8
    }
}

/// Project every `cols`-wide row of `mat_q16` onto the integer hypersphere of radius `radius_q16`.
pub fn project_matrix_rows_sphere_q16(mat_q16: &mut [i32], cols: usize, radius_q16: u32) {
    if cols == 0 || radius_q16 == 0 {
        return;
    }
    let target = radius_q16 as i64;
    for row in mat_q16.chunks_exact_mut(cols) {
        let norm = l2_norm_q16(row) as i64;
        if norm < 64 {
            continue;
        }
        for w in row.iter_mut() {
            let scaled = ((*w as i64).saturating_mul(target)) / norm;
            *w = scaled.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
    }
}
