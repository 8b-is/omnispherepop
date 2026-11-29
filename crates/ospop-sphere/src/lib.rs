#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

//! `ospop-sphere` — Sovereign `#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`
//! fusion of:
//! 1. **Part 1 (MaxText / Orbax → SafeTensors / `.8bq` Bridge):** Pure-Rust Flax/MaxText
//!    canonical `PARAM_MAPPING`, fused stride-transposed `(in, out) -> (out, in)` integer
//!    Walsh-Hadamard + balanced ternary `{-1, 0, +1}` quantization, zero-dequantization
//!    bitplane (`pos_mask`/`neg_mask`) GEMV, and `#![no_std]` SafeTensors + `8BQ0` wire codecs.
//! 2. **Part 2 (`SphereJax` — In a Loop, In a Sphere):** Pure-functional JAX-like PyTree
//!    (`SphereMlpParams`), zero-allocation Q16 reverse-mode autograd with Ternary STE QAT +
//!    orthogonal Hadamard rotation, exact integer Hypersphere Geodesic Projection (`||W||_2 = R`),
//!    and the `{<3,<3,<3 x 108}` `SphereLoop108` fusing `SkipStepAdamW`, `CORDIS` reversible
//!    rollback guard, and `PHX-USP` 4-backend (`Cpu == Apple == Amd == Nvidia`) verification.

extern crate alloc;

pub mod bonsai_cascade;
pub mod maxtext_bridge;
pub mod safetensors_wire;
pub mod sphere_autograd;
pub mod sphere_loop108;
pub mod sphere_tree;
pub mod ultra_pq_maxtext;
pub mod ultra_pq_moe;

/// Fixed-point Q16 unit (`1.0 == 65536`).
pub const Q16_ONE: i32 = 1 << 16;

/// Canonical 108-bead spherical loop count (`3 x 36`, `12 x 9`, matching `PHX_MALA_MODULUS`).
pub const SPHERE_MALA_BEADS: usize = 108;

/// Coprime rational scale `scale = p_num / 2^q_shift`, matching `8b-esmlx-quant`'s `PQMeta`.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PQScale {
    pub p_num: u16,
    pub q_shift: u8,
    pub zero_pt: i8,
}

const _: () = assert!(core::mem::size_of::<PQScale>() == 4);

impl PQScale {
    /// Convert a positive Q16 scale (`alpha_q16`, where `1.0 == 65536`) into a coprime
    /// `(p_num, q_shift)` rational with exact `FP_OPS = 0` bit-reduction.
    #[inline]
    #[must_use]
    pub const fn from_q16(alpha_q16: u32) -> Self {
        if alpha_q16 == 0 {
            return Self {
                p_num: 1,
                q_shift: 16,
                zero_pt: 0,
            };
        }
        let mut p = alpha_q16;
        let mut q: u8 = 16;
        // Shift right until p fits in u16 while tracking exponent
        while p > u16::MAX as u32 && q > 0 {
            p = (p + 1) >> 1;
            q -= 1;
        }
        if p > u16::MAX as u32 {
            p = u16::MAX as u32;
        }
        // Reduce trailing powers of two to maintain coprimality with 2^q_shift
        while p > 1 && (p & 1) == 0 && q > 0 {
            p >>= 1;
            q -= 1;
        }
        Self {
            p_num: if p == 0 { 1 } else { p as u16 },
            q_shift: q,
            zero_pt: 0,
        }
    }

    /// Reconstruct approximate Q16 scale (`p_num * 2^(16 - q_shift)`).
    #[inline]
    #[must_use]
    pub const fn to_q16(self) -> i32 {
        let p = self.p_num as i64;
        let v = if self.q_shift <= 16 {
            p << (16 - self.q_shift)
        } else {
            p >> (self.q_shift - 16)
        };
        if v > i32::MAX as i64 {
            i32::MAX
        } else {
            v as i32
        }
    }

    /// Apply rational scale to an `i64` accumulator: `(acc * p_num) >> q_shift` (rounded).
    #[inline]
    #[must_use]
    pub const fn apply_i64(self, acc: i64) -> i64 {
        let scaled = acc.saturating_mul(self.p_num as i64);
        if self.q_shift == 0 {
            scaled
        } else {
            let half = 1i64 << (self.q_shift - 1);
            if scaled >= 0 {
                (scaled + half) >> self.q_shift
            } else {
                -((-scaled + half) >> self.q_shift)
            }
        }
    }
}
