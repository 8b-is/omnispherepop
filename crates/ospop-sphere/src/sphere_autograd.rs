//! Zero-allocation, zero-float (`FP_OPS = 0`) Q16 Reverse-Mode Autograd
//! with on-the-fly **Ternary STE QAT** and **Orthogonal Walsh-Hadamard** rotation.

use alloc::vec;
use alloc::vec::Vec;

use phx_usp::hadamard_block_i32;

use crate::sphere_tree::SphereMlpParams;
use crate::PQScale;

/// Forward / backward quantization mode for `SphereAutograd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    /// Standard Q16 latent forward/backward (used for baseline PTQ comparison).
    FullQ16,
    /// On-the-fly balanced ternary `{-1, 0, +1}` with `PQScale` + Straight-Through Estimator.
    TernarySte { hadamard: bool },
}

/// Pre-allocated scratchpad arena reused across all 108 beads (`0` heap allocs inside hot loop!).
#[derive(Clone, Debug)]
pub struct SphereScratch {
    pub batch: usize,
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    // Effective (possibly Hadamard-rotated ternary) forward weights
    pub w1_eff: Vec<i32>,
    pub w2_eff: Vec<i32>,
    pub w1_row_scales: Vec<i32>,
    pub w2_row_scales: Vec<i32>,
    // Rotated input / hidden buffers (for exact H(x) * H(w)^T = x * w^T)
    pub x_rot: Vec<i32>,
    pub h_rot: Vec<i32>,
    // Forward activations
    pub z1: Vec<i32>,
    pub h_act: Vec<i32>,
    pub y_hat: Vec<i32>,
    // Backward VJP buffers
    pub d_yhat: Vec<i32>,
    pub d_h: Vec<i32>,
    pub d_z1: Vec<i32>,
    pub d_w1: Vec<i32>,
    pub d_b1: Vec<i32>,
    pub d_w2: Vec<i32>,
    pub d_b2: Vec<i32>,
    // Flattened views for SkipStepAdamW + CORDIS rollback
    pub flat_params: Vec<i32>,
    pub flat_grads: Vec<i32>,
    pub flat_m: Vec<i32>,
    pub flat_v: Vec<u64>,
    pub flat_delta_trits: Vec<i8>,
    pub best_flat_params: Vec<i32>,
}

impl SphereScratch {
    /// Allocate all arena slices once before entering the 108-bead loop.
    #[must_use]
    pub fn new(batch: usize, in_dim: usize, hidden_dim: usize, out_dim: usize) -> Self {
        let num_params = hidden_dim * in_dim + hidden_dim + out_dim * hidden_dim + out_dim;
        Self {
            batch,
            in_dim,
            hidden_dim,
            out_dim,
            w1_eff: vec![0; hidden_dim * in_dim],
            w2_eff: vec![0; out_dim * hidden_dim],
            w1_row_scales: vec![0; hidden_dim],
            w2_row_scales: vec![0; out_dim],
            x_rot: vec![0; batch * in_dim],
            h_rot: vec![0; batch * hidden_dim],
            z1: vec![0; batch * hidden_dim],
            h_act: vec![0; batch * hidden_dim],
            y_hat: vec![0; batch * out_dim],
            d_yhat: vec![0; batch * out_dim],
            d_h: vec![0; batch * hidden_dim],
            d_z1: vec![0; batch * hidden_dim],
            d_w1: vec![0; hidden_dim * in_dim],
            d_b1: vec![0; hidden_dim],
            d_w2: vec![0; out_dim * hidden_dim],
            d_b2: vec![0; out_dim],
            flat_params: vec![0; num_params],
            flat_grads: vec![0; num_params],
            flat_m: vec![0; num_params],
            flat_v: vec![0; num_params],
            flat_delta_trits: vec![0; num_params],
            best_flat_params: vec![0; num_params],
        }
    }

    /// Pack computed `(d_w1, d_b1, d_w2, d_b2)` into `flat_grads` (`0` allocs).
    pub fn pack_flat_grads(&mut self) {
        let mut o = 0;
        self.flat_grads[o..o + self.d_w1.len()].copy_from_slice(&self.d_w1);
        o += self.d_w1.len();
        self.flat_grads[o..o + self.d_b1.len()].copy_from_slice(&self.d_b1);
        o += self.d_b1.len();
        self.flat_grads[o..o + self.d_w2.len()].copy_from_slice(&self.d_w2);
        o += self.d_w2.len();
        self.flat_grads[o..o + self.d_b2.len()].copy_from_slice(&self.d_b2);
    }
}

/// Quantize each row of `src` into balanced ternary (`{-alpha, 0, +alpha}`) in `dst`
/// with optional in-place orthogonal Walsh-Hadamard rotation (`FP_OPS = 0`).
pub fn quantize_matrix_rows_ternary_ste(
    src: &[i32],
    dst: &mut [i32],
    row_scales: &mut [i32],
    cols: usize,
    hadamard: bool,
) {
    let do_h = hadamard && cols.is_power_of_two() && cols >= 2;
    for ((src_row, dst_row), scale_slot) in src
        .chunks_exact(cols)
        .zip(dst.chunks_exact_mut(cols))
        .zip(row_scales.iter_mut())
    {
        dst_row.copy_from_slice(src_row);
        if do_h {
            hadamard_block_i32(dst_row, cols);
        }

        let mut abs_sum: u64 = 0;
        for &v in dst_row.iter() {
            abs_sum = abs_sum.saturating_add(v.unsigned_abs() as u64);
        }
        let mean_abs = abs_sum / (cols as u64);
        let thresh = (mean_abs * 7) / 10;

        let mut nz_sum: u64 = 0;
        let mut nz_cnt: u64 = 0;
        for &v in dst_row.iter() {
            let mag = v.unsigned_abs() as u64;
            if mag > thresh {
                nz_sum = nz_sum.saturating_add(mag);
                nz_cnt += 1;
            }
        }
        let alpha_raw = nz_sum
            .checked_div(nz_cnt)
            .unwrap_or(mean_abs)
            .min(u32::MAX as u64) as u32;
        let alpha_pq = PQScale::from_q16(alpha_raw).to_q16();
        *scale_slot = alpha_pq;

        for v in dst_row.iter_mut() {
            let mag = v.unsigned_abs() as u64;
            if mag > thresh {
                *v = if *v > 0 { alpha_pq } else { -alpha_pq };
            } else {
                *v = 0;
            }
        }
    }
}

/// Pure-functional Q16 Forward + MSE Loss + Reverse-Mode VJP (`FP_OPS = 0`, `0` heap allocs).
/// Returns `(mse_q16, effective_hadamard_w1, effective_hadamard_w2)`.
pub fn forward_and_vjp_q16(
    params: &SphereMlpParams,
    x_q16: &[i32],
    y_q16: &[i32],
    mode: QuantMode,
    sc: &mut SphereScratch,
) -> u64 {
    let b = sc.batch;
    let in_d = sc.in_dim;
    let hid_d = sc.hidden_dim;
    let out_d = sc.out_dim;

    // 1. Prepare effective weights & optional orthogonal input rotation
    let (h1, h2) = match mode {
        QuantMode::FullQ16 => {
            sc.w1_eff.copy_from_slice(&params.w1);
            sc.w2_eff.copy_from_slice(&params.w2);
            sc.x_rot.copy_from_slice(x_q16);
            (false, false)
        }
        QuantMode::TernarySte { hadamard } => {
            let do_h1 = hadamard && in_d.is_power_of_two() && in_d >= 2;
            let do_h2 = hadamard && hid_d.is_power_of_two() && hid_d >= 2;
            quantize_matrix_rows_ternary_ste(
                &params.w1,
                &mut sc.w1_eff,
                &mut sc.w1_row_scales,
                in_d,
                do_h1,
            );
            quantize_matrix_rows_ternary_ste(
                &params.w2,
                &mut sc.w2_eff,
                &mut sc.w2_row_scales,
                hid_d,
                do_h2,
            );
            sc.x_rot.copy_from_slice(x_q16);
            if do_h1 {
                for row in sc.x_rot.chunks_exact_mut(in_d) {
                    hadamard_block_i32(row, in_d);
                }
            }
            (do_h1, do_h2)
        }
    };

    // 2. Layer 1 Forward: z1 = x_rot @ w1_eff^T + b1, h_act = LeakyReLU_1_8(z1)
    for sample in 0..b {
        let x_row = &sc.x_rot[sample * in_d..(sample + 1) * in_d];
        let z_row = &mut sc.z1[sample * hid_d..(sample + 1) * hid_d];
        let h_row = &mut sc.h_act[sample * hid_d..(sample + 1) * hid_d];

        for h in 0..hid_d {
            let w_row = &sc.w1_eff[h * in_d..(h + 1) * in_d];
            let mut acc: i64 = (params.b1[h] as i64) << 16;
            for i in 0..in_d {
                acc += (x_row[i] as i64) * (w_row[i] as i64);
            }
            let z = (acc >> 16).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            z_row[h] = z;
            // Integer LeakyReLU (slope 1/8 for negative half -> zero dead neurons!)
            h_row[h] = if z >= 0 { z } else { z >> 3 };
        }
    }

    // Rotate h_act if Layer 2 uses Hadamard
    sc.h_rot.copy_from_slice(&sc.h_act);
    if h2 {
        for row in sc.h_rot.chunks_exact_mut(hid_d) {
            hadamard_block_i32(row, hid_d);
        }
    }

    // 3. Layer 2 Forward: y_hat = h_rot @ w2_eff^T + b2 + MSE Loss
    let total_outs = (b * out_d).max(1) as i64;
    let mut loss_sum_q16: u64 = 0;

    for sample in 0..b {
        let hr = &sc.h_rot[sample * hid_d..(sample + 1) * hid_d];
        let yh_row = &mut sc.y_hat[sample * out_d..(sample + 1) * out_d];
        let dy_row = &mut sc.d_yhat[sample * out_d..(sample + 1) * out_d];
        let y_row = &y_q16[sample * out_d..(sample + 1) * out_d];

        for o in 0..out_d {
            let w_row = &sc.w2_eff[o * hid_d..(o + 1) * hid_d];
            let mut acc: i64 = (params.b2[o] as i64) << 16;
            for h in 0..hid_d {
                acc += (hr[h] as i64) * (w_row[h] as i64);
            }
            let yh = (acc >> 16).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            yh_row[o] = yh;

            let err = (yh as i64) - (y_row[o] as i64);
            let sq_q16 = ((err.unsigned_abs()).saturating_mul(err.unsigned_abs())) >> 16;
            loss_sum_q16 = loss_sum_q16.saturating_add(sq_q16);
            // dL/dy_hat = 2 * (y_hat - y) / (B * O)
            dy_row[o] = ((err * 2) / total_outs).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
    }
    let mse_q16 = loss_sum_q16 / (total_outs as u64);

    // 4. Backward Layer 2 VJP (zero-alloc accumulation)
    sc.d_w2.fill(0);
    sc.d_b2.fill(0);
    sc.d_h.fill(0);

    for sample in 0..b {
        let dy_row = &sc.d_yhat[sample * out_d..(sample + 1) * out_d];
        let hr = &sc.h_rot[sample * hid_d..(sample + 1) * hid_d];
        let dh_row = &mut sc.d_h[sample * hid_d..(sample + 1) * hid_d];

        for o in 0..out_d {
            let dy = dy_row[o] as i64;
            sc.d_b2[o] = sc.d_b2[o].saturating_add(dy_row[o]);
            let dw2_row = &mut sc.d_w2[o * hid_d..(o + 1) * hid_d];
            let w2_row = &sc.w2_eff[o * hid_d..(o + 1) * hid_d];
            for h in 0..hid_d {
                dw2_row[h] = dw2_row[h].saturating_add(((dy * (hr[h] as i64)) >> 16) as i32);
                dh_row[h] = dh_row[h].saturating_add(((dy * (w2_row[h] as i64)) >> 16) as i32);
            }
        }
    }

    // If Layer 2 used Hadamard, rotate gradients back into latent space (H^T = H)
    if h2 {
        for row in sc.d_w2.chunks_exact_mut(hid_d) {
            hadamard_block_i32(row, hid_d);
        }
        for row in sc.d_h.chunks_exact_mut(hid_d) {
            hadamard_block_i32(row, hid_d);
        }
    }

    // 5. Backward LeakyReLU_1_8 + Layer 1 VJP
    for idx in 0..(b * hid_d) {
        sc.d_z1[idx] = if sc.z1[idx] >= 0 {
            sc.d_h[idx]
        } else {
            sc.d_h[idx] >> 3
        };
    }

    sc.d_w1.fill(0);
    sc.d_b1.fill(0);
    for sample in 0..b {
        let dz_row = &sc.d_z1[sample * hid_d..(sample + 1) * hid_d];
        let xr = &sc.x_rot[sample * in_d..(sample + 1) * in_d];
        for h in 0..hid_d {
            let dz = dz_row[h] as i64;
            sc.d_b1[h] = sc.d_b1[h].saturating_add(dz_row[h]);
            let dw1_row = &mut sc.d_w1[h * in_d..(h + 1) * in_d];
            for i in 0..in_d {
                dw1_row[i] = dw1_row[i].saturating_add(((dz * (xr[i] as i64)) >> 16) as i32);
            }
        }
    }

    if h1 {
        for row in sc.d_w1.chunks_exact_mut(in_d) {
            hadamard_block_i32(row, in_d);
        }
    }

    // STE saturation damping in TernarySte mode: prevent runaway latent weights beyond 2.5 * alpha
    if matches!(mode, QuantMode::TernarySte { .. }) {
        for (h, &scale) in sc.w1_row_scales.iter().enumerate() {
            let cap = (scale as i64).saturating_mul(5) >> 1;
            if cap > 0 {
                let w_row = &params.w1[h * in_d..(h + 1) * in_d];
                let g_row = &mut sc.d_w1[h * in_d..(h + 1) * in_d];
                for i in 0..in_d {
                    if (w_row[i].unsigned_abs() as i64) > cap {
                        g_row[i] >>= 2;
                    }
                }
            }
        }
        for (o, &scale) in sc.w2_row_scales.iter().enumerate() {
            let cap = (scale as i64).saturating_mul(5) >> 1;
            if cap > 0 {
                let w_row = &params.w2[o * hid_d..(o + 1) * hid_d];
                let g_row = &mut sc.d_w2[o * hid_d..(o + 1) * hid_d];
                for h in 0..hid_d {
                    if (w_row[h].unsigned_abs() as i64) > cap {
                        g_row[h] >>= 2;
                    }
                }
            }
        }
    }

    sc.pack_flat_grads();
    mse_q16
}

/// Evaluate pure quantized ternary inference MSE (`FP_OPS = 0`, zero FP dequantization).
#[must_use]
pub fn eval_ternary_mse_q16(
    params: &SphereMlpParams,
    x_q16: &[i32],
    y_q16: &[i32],
    hadamard: bool,
    sc: &mut SphereScratch,
) -> u64 {
    forward_and_vjp_q16(params, x_q16, y_q16, QuantMode::TernarySte { hadamard }, sc)
}
