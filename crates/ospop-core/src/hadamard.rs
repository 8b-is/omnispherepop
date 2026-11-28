//! Orthonormal block-wise Walsh-Hadamard transform (FWHT) for outlier dispersion
//! before ternary quantization.
//!
//! For any power-of-two block size `G`, the normalized Sylvester matrix `H_G`
//! satisfies `H_G = H_G^T = H_G^{-1}`. Rotating weights (`W' = W H_G`) spreads
//! heavy-tailed channel outliers uniformly across all `G` coordinates while
//! preserving L2 norm and inner products exactly (`(x H_G)(W H_G)^T = x W^T`).
//!
//! Uses fused radix-4 register butterflies, `split_at_mut` bounds-check-elided
//! vectorizable stages, and 16×16 cache-tiled transposes (`#![forbid(unsafe_code)]`).

/// In-place orthonormal block-wise Walsh-Hadamard transform of size `block_size`.
pub fn fwht_in_place(weights: &mut [f32], block_size: usize) -> Result<(), String> {
    if block_size == 0 || !block_size.is_power_of_two() {
        return Err(format!(
            "hadamard block_size must be a positive power of two, got {block_size}"
        ));
    }
    if weights.len() % block_size != 0 {
        return Err(format!(
            "hadamard weight length {} is not divisible by block_size {block_size}",
            weights.len()
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("hadamard input contains non-finite weight".into());
    }
    if block_size == 1 {
        return Ok(());
    }

    let inv_sqrt = (1.0f64 / (block_size as f64).sqrt()) as f32;

    for block in weights.chunks_exact_mut(block_size) {
        fwht_single_block_f32(block, inv_sqrt)?;
    }
    Ok(())
}

#[inline]
fn fwht_single_block_f32(block: &mut [f32], inv_sqrt: f32) -> Result<(), String> {
    let n = block.len();
    let mut stride = 1usize;

    // Fused Radix-8 stages 1, 2, & 3 (strides 1, 2, 4 in registers — 3x less memory traffic).
    if n >= 8 {
        for oct in block.chunks_exact_mut(8) {
            let a0 = oct[0] + oct[1];
            let a1 = oct[0] - oct[1];
            let a2 = oct[2] + oct[3];
            let a3 = oct[2] - oct[3];
            let a4 = oct[4] + oct[5];
            let a5 = oct[4] - oct[5];
            let a6 = oct[6] + oct[7];
            let a7 = oct[6] - oct[7];

            let b0 = a0 + a2;
            let b1 = a1 + a3;
            let b2 = a0 - a2;
            let b3 = a1 - a3;
            let b4 = a4 + a6;
            let b5 = a5 + a7;
            let b6 = a4 - a6;
            let b7 = a5 - a7;

            oct[0] = b0 + b4;
            oct[1] = b1 + b5;
            oct[2] = b2 + b6;
            oct[3] = b3 + b7;
            oct[4] = b0 - b4;
            oct[5] = b1 - b5;
            oct[6] = b2 - b6;
            oct[7] = b3 - b7;
        }
        stride = 8;
    } else if n == 4 {
        let a0 = block[0] + block[1];
        let a1 = block[0] - block[1];
        let a2 = block[2] + block[3];
        let a3 = block[2] - block[3];
        block[0] = a0 + a2;
        block[1] = a1 + a3;
        block[2] = a0 - a2;
        block[3] = a1 - a3;
        stride = 4;
    } else if n == 2 {
        let a = block[0];
        let b = block[1];
        block[0] = a + b;
        block[1] = a - b;
        stride = 2;
    }

    // Remaining power-of-two stages using `split_at_mut` so LLVM proves non-aliasing
    // and emits packed SIMD `fadd.4s`/`fsub.4s` with zero bounds checks.
    while stride < n {
        let step = stride << 1;
        for chunk in block.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(stride);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let va = *a;
                let vb = *b;
                *a = va + vb;
                *b = va - vb;
            }
        }
        stride = step;
    }

    // Scale in-place and guard against overflow.
    for v in block.iter_mut() {
        *v *= inv_sqrt;
    }
    if block.iter().any(|v| !v.is_finite()) {
        return Err("hadamard transform overflowed f32".into());
    }
    Ok(())
}

/// Apply an orthonormal block-wise Walsh-Hadamard transform of size `block_size`.
pub fn fwht_blocks(weights: &[f32], block_size: usize) -> Result<Vec<f32>, String> {
    let mut out = weights.to_vec();
    fwht_in_place(&mut out, block_size)?;
    Ok(out)
}

/// Cache-blocked 16×16 tiled transpose (`rows x cols` -> `cols x rows`).
fn transpose_tiled(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    const TILE: usize = 16;
    let mut r0 = 0usize;
    while r0 < rows {
        let r_end = (r0 + TILE).min(rows);
        let mut c0 = 0usize;
        while c0 < cols {
            let c_end = (c0 + TILE).min(cols);
            for r in r0..r_end {
                let src_row = &src[r * cols..];
                for c in c0..c_end {
                    dst[c * rows + r] = src_row[c];
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
}

/// Apply a two-sided orthonormal block-wise Walsh-Hadamard transform `H_L W H_R`
/// to a row-major `rows x cols` matrix (block size `block_size` on both axes).
///
/// Self-inverse (`fwht_2d(&fwht_2d(w, r, c, g)?, r, c, g)? ≈ w`) and L2-preserving.
pub fn fwht_2d(
    weights: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
) -> Result<Vec<f32>, String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "hadamard 2d dimensions must be positive, got {rows}x{cols}"
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("hadamard 2d shape overflow: {rows}x{cols}"))?;
    if weights.len() != expected {
        return Err(format!(
            "hadamard 2d length mismatch: got {} values for {rows}x{cols} (expected {expected})",
            weights.len()
        ));
    }
    if block_size == 0 || !block_size.is_power_of_two() {
        return Err(format!(
            "hadamard block_size must be a positive power of two, got {block_size}"
        ));
    }
    if rows % block_size != 0 || cols % block_size != 0 {
        return Err(format!(
            "hadamard 2d shape {rows}x{cols} is not divisible by block_size {block_size}"
        ));
    }

    // 1. Right-multiply in-place (`W H_R`).
    let mut buf = weights.to_vec();
    fwht_in_place(&mut buf, block_size)?;
    // 2. Tiled transpose -> transform columns in-place -> tiled transpose back into `buf`.
    let mut transposed = vec![0.0f32; expected];
    transpose_tiled(&buf, &mut transposed, rows, cols);
    fwht_in_place(&mut transposed, block_size)?;
    transpose_tiled(&transposed, &mut buf, cols, rows);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize;

    #[test]
    fn fwht_is_self_inverse_and_preserves_l2_norm() {
        let input: Vec<f32> = (0..256)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.5 - 0.3)
            .collect();
        let rotated = fwht_blocks(&input, 128).unwrap();
        let restored = fwht_blocks(&rotated, 128).unwrap();

        let norm_in: f64 = input.iter().map(|x| f64::from(*x).powi(2)).sum();
        let norm_rot: f64 = rotated.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((norm_in - norm_rot).abs() < 1e-4, "{norm_in} vs {norm_rot}");

        let max_err = input
            .iter()
            .zip(&restored)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "round-trip max_err={max_err}");
    }

    #[test]
    fn fwht_disperses_outliers_and_reduces_ternary_mse() {
        let mut weights: Vec<f32> = (0..128).map(|i| ((i as f32 * 0.73).sin()) * 0.25).collect();
        weights[0] = 4.5;
        weights[17] = -3.8;
        weights[63] = 2.9;

        let plain_max = weights.iter().map(|w| w.abs()).fold(0.0f32, f32::max);
        let plain_groups = quantize::quantize(&weights, 128, None).unwrap();
        let plain_recon = quantize::reconstruct(&plain_groups);
        let plain_mse: f64 = weights
            .iter()
            .zip(&plain_recon)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / weights.len() as f64;

        let rot = fwht_blocks(&weights, 128).unwrap();
        let rot_max = rot.iter().map(|w| w.abs()).fold(0.0f32, f32::max);
        let rot_groups = quantize::quantize(&rot, 128, None).unwrap();
        let rot_recon = fwht_blocks(&quantize::reconstruct(&rot_groups), 128).unwrap();
        let rot_mse: f64 = weights
            .iter()
            .zip(&rot_recon)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / weights.len() as f64;

        assert!(
            rot_max < plain_max * 0.5,
            "expected outlier peak dispersion: rot_max={rot_max} vs plain_max={plain_max}"
        );
        assert!(
            rot_mse < plain_mse,
            "expected hadamard rotation to reduce heavy-tailed MSE: rot={rot_mse} vs plain={plain_mse}"
        );
    }

    #[test]
    fn fwht_2d_is_self_inverse_and_preserves_l2_norm() {
        let rows = 32;
        let cols = 32;
        let input: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.29).cos()) * 1.7 + 0.1)
            .collect();
        let rotated = fwht_2d(&input, rows, cols, 16).unwrap();
        let restored = fwht_2d(&rotated, rows, cols, 16).unwrap();

        let norm_in: f64 = input.iter().map(|x| f64::from(*x).powi(2)).sum();
        let norm_rot: f64 = rotated.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((norm_in - norm_rot).abs() < 1e-3, "{norm_in} vs {norm_rot}");

        let max_err = input
            .iter()
            .zip(&restored)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "2d round-trip max_err={max_err}");
    }

    #[test]
    fn fwht_rejects_bad_block_size_length_and_nonfinite() {
        assert!(fwht_blocks(&[1.0; 128], 0).is_err());
        assert!(fwht_blocks(&[1.0; 128], 96).is_err());
        assert!(fwht_blocks(&[1.0; 100], 64).is_err());
        assert!(fwht_blocks(&[f32::NAN, 0.0, 0.0, 0.0], 4).is_err());
        assert!(fwht_2d(&[1.0; 64], 8, 8, 16).is_err());
        assert!(fwht_2d(&[1.0; 64], 4, 8, 4).is_err());
    }
}
