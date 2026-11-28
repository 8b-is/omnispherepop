//! Orthonormal block-wise Walsh-Hadamard transform (FWHT) for outlier dispersion
//! before ternary quantization.
//!
//! For any power-of-two block size `G`, the normalized Sylvester matrix `H_G`
//! satisfies `H_G = H_G^T = H_G^{-1}`. Rotating weights (`W' = W H_G`) spreads
//! heavy-tailed channel outliers uniformly across all `G` coordinates while
//! preserving L2 norm and inner products exactly (`(x H_G)(W H_G)^T = x W^T`).

/// Apply an orthonormal block-wise Walsh-Hadamard transform of size `block_size`.
///
/// Rejects `block_size == 0`, non-power-of-two `block_size`, non-finite weights,
/// or input lengths that are not exact multiples of `block_size`.
pub fn fwht_blocks(weights: &[f32], block_size: usize) -> Result<Vec<f32>, String> {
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

    let inv_sqrt = 1.0f64 / (block_size as f64).sqrt();
    let mut out = Vec::with_capacity(weights.len());
    let mut buf = vec![0.0f64; block_size];

    for chunk in weights.chunks_exact(block_size) {
        for (dst, &src) in buf.iter_mut().zip(chunk) {
            *dst = f64::from(src);
        }
        let mut stride = 1usize;
        while stride < block_size {
            let step = stride * 2;
            let mut i = 0usize;
            while i < block_size {
                for j in 0..stride {
                    let a = buf[i + j];
                    let b = buf[i + j + stride];
                    buf[i + j] = a + b;
                    buf[i + j + stride] = a - b;
                }
                i += step;
            }
            stride = step;
        }
        for &v in &buf {
            let scaled = (v * inv_sqrt) as f32;
            if !scaled.is_finite() {
                return Err("hadamard transform overflowed f32".into());
            }
            out.push(scaled);
        }
    }
    Ok(out)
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
        // Heavy-tailed transformer-like group: dense small weights plus a few large outliers
        // that inflate the per-group ternary scale unless dispersed by Walsh-Hadamard.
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
    fn fwht_rejects_bad_block_size_length_and_nonfinite() {
        assert!(fwht_blocks(&[1.0; 128], 0).is_err());
        assert!(fwht_blocks(&[1.0; 128], 96).is_err());
        assert!(fwht_blocks(&[1.0; 100], 64).is_err());
        assert!(fwht_blocks(&[f32::NAN, 0.0, 0.0, 0.0], 4).is_err());
    }
}
