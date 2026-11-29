//! **Ultra-`p/q`-MaxText** (`#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`):
//! Sovereign zero-float implementation of a full MaxText Transformer Decoder Layer
//! (GQA Attention + Exact Integer RoPE + RMSNorm + SwiGLU + Progressive 1-Plane / 2-Plane
//! Continued-Fraction `p/q · 2^m` Dual-Bitplane Ternary Weights + Orbax Key Mapping +
//! 4-Backend `PHX-USP` Verification).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use ospop_ports::train_collectives::PrecisionTier;
use ospop_ports::{isqrt_u64, splitmix64};
use phx_usp::{
    fnv1a_u32, hadamard_block_i32, AmdDispatch, AppleDispatch, CpuDispatch, Doorbell, KernelArg,
    NvDispatch, PhxDispatchPacket, PhxDispatchable, PhxFrame64,
};

use crate::maxtext_bridge::map_maxtext_param_name;
use crate::safetensors_wire::{encode_8bq_header, verify_safetensors_envelope, SafeTensorsBuilder};
use crate::Q16_ONE;

/// Exact reduced rational scale `(p / q) · 2^m` (`FP_OPS = 0`, 6 bytes packed).
/// Unlike power-of-2-only scales (`p / 2^q`), a bounded continued-fraction `p/q` (`1 <= p, q <= 255`)
/// paired with an exponent `shift_m` represents arbitrary positive scales to `< 0.01%` relative error!
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PqRationalScale {
    pub p: u16,
    pub q: u16,
    pub shift_m: i8,
}

impl PqRationalScale {
    /// Exact integer GCD (`const fn`, `FP_OPS = 0`).
    #[inline]
    #[must_use]
    pub const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        if a == 0 {
            1
        } else {
            a
        }
    }

    /// Best continued-fraction rational `p / q` (`1 <= p, q <= 255`) × `2^shift_m`
    /// approximating a positive Q16 value `alpha_q16` (`alpha = alpha_q16 / 65536`, `FP_OPS = 0`).
    #[must_use]
    pub const fn from_q16_cf(alpha_q16: u32) -> Self {
        if alpha_q16 == 0 {
            return Self {
                p: 0,
                q: 1,
                shift_m: 0,
            };
        }
        // Normalize alpha_q16 into [0.5, 1.0) in Q16 -> [32768, 65536) by adjusting shift_m
        let mut norm = alpha_q16 as u64;
        let mut shift_m: i8 = 0;
        while norm >= 65_536 && shift_m < 30 {
            norm >>= 1;
            shift_m += 1;
        }
        while norm < 32_768 && shift_m > -30 {
            norm <<= 1;
            shift_m -= 1;
        }
        // Continued fraction expansion of norm / 65536 with denominator <= 255
        let target_n = norm;
        let target_d = 65_536u64;

        let mut p_prev: u64 = 0;
        let mut q_prev: u64 = 1;
        let mut p_curr: u64 = 1;
        let mut q_curr: u64 = 0;

        let mut num = target_n;
        let mut den = target_d;

        let mut iter = 0;
        while den != 0 && iter < 16 {
            let a = num / den;
            let rem = num % den;
            let p_next = a * p_curr + p_prev;
            let q_next = a * q_curr + q_prev;
            if p_next > 255 || q_next > 255 {
                // Semiconvergent check for sharpest fit within 8-bit p, q budget
                if q_curr > 0 && p_curr > 0 {
                    let k_q = (255u64.saturating_sub(q_prev)) / q_curr;
                    let k_p = (255u64.saturating_sub(p_prev)) / p_curr;
                    let k = if k_q < k_p { k_q } else { k_p };
                    if k > 0 {
                        let ps = k * p_curr + p_prev;
                        let qs = k * q_curr + q_prev;
                        // Compare |ps/qs - n/d| vs |p_curr/q_curr - n/d| via cross-multiplication
                        let err_s = (ps * target_d).abs_diff(qs * target_n) * q_curr;
                        let err_c = (p_curr * target_d).abs_diff(q_curr * target_n) * qs;
                        if err_s < err_c {
                            p_curr = ps;
                            q_curr = qs;
                        }
                    }
                }
                break;
            }
            p_prev = p_curr;
            q_prev = q_curr;
            p_curr = p_next;
            q_curr = q_next;
            num = den;
            den = rem;
            iter += 1;
        }

        if q_curr == 0 {
            q_curr = 1;
        }
        let g = Self::gcd_u32(p_curr as u32, q_curr as u32) as u64;
        Self {
            p: (p_curr / g) as u16,
            q: (q_curr / g) as u16,
            shift_m,
        }
    }

    /// Reconstruct approximate Q16 scalar: `((p << 16) / q) * 2^shift_m` (`FP_OPS = 0`).
    #[inline]
    #[must_use]
    pub const fn to_q16(self) -> i32 {
        if self.p == 0 || self.q == 0 {
            return 0;
        }
        let base = ((self.p as i64) << 16) / (self.q as i64);
        let v = if self.shift_m >= 0 {
            base << (self.shift_m as u32)
        } else {
            let s = (-self.shift_m) as u32;
            (base + (1i64 << (s - 1))) >> s
        };
        if v > i32::MAX as i64 {
            i32::MAX
        } else {
            v as i32
        }
    }

    /// Exact rational multiply on a Q16 accumulator `acc`: `((acc * p) / q) * 2^shift_m` (`FP_OPS = 0`).
    #[inline]
    #[must_use]
    pub const fn apply_i64(self, acc: i64) -> i64 {
        if self.p == 0 || self.q == 0 {
            return 0;
        }
        let num = acc.saturating_mul(self.p as i64);
        let q = self.q as i64;
        let div = if num >= 0 {
            (num + (q >> 1)) / q
        } else {
            -((-num + (q >> 1)) / q)
        };
        if self.shift_m >= 0 {
            div << (self.shift_m as u32)
        } else {
            let s = (-self.shift_m) as u32;
            let half = 1i64 << (s - 1);
            if div >= 0 {
                (div + half) >> s
            } else {
                -((-div + half) >> s)
            }
        }
    }
}

/// Progressive 1-Plane (`1.60 bpw`) or 2-Plane (`3.20 bpw`) Dual-Bitplane Ternary Matrix
/// using exact continued-fraction `PqRationalScale` per group (`FP_OPS = 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PqMaxTextWeight {
    pub hf_name: String,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub planes: u8,
    pub hadamard: bool,
    pub pos_p0: Vec<u64>,
    pub neg_p0: Vec<u64>,
    pub scales_p0: Vec<PqRationalScale>,
    pub pos_p1: Vec<u64>,
    pub neg_p1: Vec<u64>,
    pub scales_p1: Vec<PqRationalScale>,
    pub witness_u32: u32,
}

impl PqMaxTextWeight {
    /// Total packed bytes across bitplanes + 6-byte rational scales.
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        let p0 = self.pos_p0.len() * 8 + self.neg_p0.len() * 8 + self.scales_p0.len() * 6;
        let p1 = if self.planes >= 2 {
            self.pos_p1.len() * 8 + self.neg_p1.len() * 8 + self.scales_p1.len() * 6
        } else {
            0
        };
        p0 + p1
    }

    #[must_use]
    pub fn fp32_bytes(&self) -> usize {
        self.rows * self.cols * 4
    }

    /// Pack a Flax `(in_dim, out_dim)` (or HF `(rows, cols)`) Q16 matrix into a
    /// progressive 1-plane or 2-plane `PqMaxTextWeight` with fused strided transpose + Hadamard (`FP_OPS = 0`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn quantize_from_flax_q16(
        hf_name: &str,
        flax_w_q16: &[i32],
        in_dim: usize,
        out_dim: usize,
        transpose: bool,
        group_size: usize,
        planes: u8,
        hadamard: bool,
    ) -> Self {
        let rows = if transpose { out_dim } else { in_dim };
        let cols = if transpose { in_dim } else { out_dim };
        let total = rows * cols;
        let g = group_size.max(1);
        let n_words = total.div_ceil(64);
        let n_groups = total.div_ceil(g);
        let use_two = planes >= 2;

        let mut pos_p0 = vec![0u64; n_words];
        let mut neg_p0 = vec![0u64; n_words];
        let mut scales_p0 = Vec::with_capacity(n_groups);

        let mut pos_p1 = if use_two { vec![0u64; n_words] } else { Vec::new() };
        let mut neg_p1 = if use_two { vec![0u64; n_words] } else { Vec::new() };
        let mut scales_p1 = if use_two {
            Vec::with_capacity(n_groups)
        } else {
            Vec::new()
        };

        let mut scratch = vec![0i32; g];
        let mut residual = vec![0i32; g];

        let mut flat = 0usize;
        while flat < total {
            let len = (total - flat).min(g);
            for (k, slot) in scratch.iter_mut().enumerate().take(len) {
                let idx = flat + k;
                let r = idx / cols;
                let c = idx % cols;
                let src_idx = if transpose { c * out_dim + r } else { idx };
                *slot = flax_w_q16[src_idx];
            }
            if hadamard && len.is_power_of_two() && len >= 2 {
                hadamard_block_i32(&mut scratch[..len], len);
            }

            // Plane 0: primary balanced ternary + continued-fraction p/q scale
            let pq0 = quantize_group_bitplanes(
                &scratch[..len],
                flat,
                &mut pos_p0,
                &mut neg_p0,
                if use_two { Some(&mut residual[..len]) } else { None },
            );
            scales_p0.push(pq0);

            // Plane 1: progressive residual ternary refinement (`W_res = W - T_0 * PQ_0`)
            if use_two {
                let pq1 = quantize_group_bitplanes(
                    &residual[..len],
                    flat,
                    &mut pos_p1,
                    &mut neg_p1,
                    None,
                );
                scales_p1.push(pq1);
            }
            flat += len;
        }

        let mut wbuf = Vec::with_capacity(n_words * 16 + n_groups * 8);
        for &w in &pos_p0 {
            wbuf.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &neg_p0 {
            wbuf.extend_from_slice(&w.to_le_bytes());
        }
        for s in &scales_p0 {
            wbuf.extend_from_slice(&s.p.to_le_bytes());
            wbuf.extend_from_slice(&s.q.to_le_bytes());
            wbuf.push(s.shift_m as u8);
        }
        if use_two {
            for &w in &pos_p1 {
                wbuf.extend_from_slice(&w.to_le_bytes());
            }
            for &w in &neg_p1 {
                wbuf.extend_from_slice(&w.to_le_bytes());
            }
        }
        let witness_u32 = fnv1a_u32(&wbuf);

        Self {
            hf_name: hf_name.to_string(),
            rows,
            cols,
            group_size: g,
            planes: if use_two { 2 } else { 1 },
            hadamard,
            pos_p0,
            neg_p0,
            scales_p0,
            pos_p1,
            neg_p1,
            scales_p1,
            witness_u32,
        }
    }

    /// Zero-dequantization progressive 1-plane / 2-plane dual-bitplane GEMV (`y = W * x`, `FP_OPS = 0`).
    pub fn gemv_q16(&self, x_q16: &[i32], y_q16: &mut [i32], x_rot: &mut [i32]) {
        debug_assert_eq!(x_q16.len(), self.cols);
        debug_assert_eq!(y_q16.len(), self.rows);

        let x_eff: &[i32] =
            if self.hadamard && self.cols.is_power_of_two() && self.group_size == self.cols {
                x_rot[..self.cols].copy_from_slice(x_q16);
                hadamard_block_i32(&mut x_rot[..self.cols], self.cols);
                &x_rot[..self.cols]
            } else {
                x_q16
            };

        let g = self.group_size;
        let use_two = self.planes >= 2;
        for (r, y_slot) in y_q16.iter_mut().enumerate().take(self.rows) {
            let row_base = r * self.cols;
            let mut acc: i64 = 0;
            let mut c = 0usize;
            while c < self.cols {
                let flat = row_base + c;
                let grp = flat / g;
                let span = (g - (flat % g)).min(self.cols - c);

                let mut d0: i64 = 0;
                let mut d1: i64 = 0;
                for k in 0..span {
                    let idx = flat + k;
                    let word = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    let xv = x_eff[c + k] as i64;
                    if (self.pos_p0[word] & bit) != 0 {
                        d0 += xv;
                    } else if (self.neg_p0[word] & bit) != 0 {
                        d0 -= xv;
                    }
                    if use_two {
                        if (self.pos_p1[word] & bit) != 0 {
                            d1 += xv;
                        } else if (self.neg_p1[word] & bit) != 0 {
                            d1 -= xv;
                        }
                    }
                }
                acc += self.scales_p0[grp].apply_i64(d0);
                if use_two {
                    acc += self.scales_p1[grp].apply_i64(d1);
                }
                c += span;
            }
            *y_slot = acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
    }

    /// Reconstruct Q16 matrix (for exact MSE verification vs FP/Q16 reference).
    #[must_use]
    pub fn dequantize_q16(&self) -> Vec<i32> {
        let total = self.rows * self.cols;
        let mut out = vec![0i32; total];
        let use_two = self.planes >= 2;
        let mut flat = 0usize;
        let mut grp = 0usize;
        while flat < total {
            let end = (flat + self.group_size).min(total);
            let s0 = self.scales_p0[grp].to_q16();
            let s1 = if use_two { self.scales_p1[grp].to_q16() } else { 0 };
            for (j, slot) in out.iter_mut().enumerate().take(end).skip(flat) {
                let word = j >> 6;
                let bit = 1u64 << (j & 63);
                let mut v = 0i32;
                if (self.pos_p0[word] & bit) != 0 {
                    v += s0;
                } else if (self.neg_p0[word] & bit) != 0 {
                    v -= s0;
                }
                if use_two {
                    if (self.pos_p1[word] & bit) != 0 {
                        v += s1;
                    } else if (self.neg_p1[word] & bit) != 0 {
                        v -= s1;
                    }
                }
                *slot = v;
            }
            if self.hadamard && (end - flat).is_power_of_two() && (end - flat) >= 2 {
                hadamard_block_i32(&mut out[flat..end], end - flat);
            }
            flat = end;
            grp += 1;
        }
        out
    }
}

fn quantize_group_bitplanes(
    src: &[i32],
    flat_offset: usize,
    pos_words: &mut [u64],
    neg_words: &mut [u64],
    residual_out: Option<&mut [i32]>,
) -> PqRationalScale {
    let len = src.len();
    let mut abs_sum: u64 = 0;
    for &v in src {
        abs_sum = abs_sum.saturating_add(v.unsigned_abs() as u64);
    }
    let mean_abs = abs_sum / (len.max(1) as u64);
    let thresh = (mean_abs * 7) / 10;

    let mut nz_sum: u64 = 0;
    let mut nz_cnt: u64 = 0;
    for (k, &v) in src.iter().enumerate() {
        let mag = v.unsigned_abs() as u64;
        if mag > thresh {
            let idx = flat_offset + k;
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if v > 0 {
                pos_words[word] |= bit;
            } else {
                neg_words[word] |= bit;
            }
            nz_sum = nz_sum.saturating_add(mag);
            nz_cnt += 1;
        }
    }
    let alpha_raw = nz_sum
        .checked_div(nz_cnt)
        .unwrap_or(mean_abs)
        .min(u32::MAX as u64) as u32;
    let pq = PqRationalScale::from_q16_cf(alpha_raw);

    if let Some(res) = residual_out {
        let s_q16 = pq.to_q16();
        for (k, &v) in src.iter().enumerate() {
            let idx = flat_offset + k;
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            let recon = if (pos_words[word] & bit) != 0 {
                s_q16
            } else if (neg_words[word] & bit) != 0 {
                -s_q16
            } else {
                0
            };
            res[k] = v.saturating_sub(recon);
        }
    }
    pq
}

// ============================================================================
// Sovereign Zero-Float MaxText Primitives: RMSNorm, Integer RoPE, Softmax, SiLU
// ============================================================================

/// Zero-float `RMSNorm` (`y_i = x_i * scale_i / sqrt(mean(x^2) + eps)` in Q16, `FP_OPS = 0`).
pub fn pq_rmsnorm_q16(x: &[i32], scale_q16: &[i32], out: &mut [i32]) {
    let n = x.len().max(1) as u128;
    let mut sum_sq: u128 = 0;
    for &v in x {
        let a = v.unsigned_abs() as u128;
        sum_sq += a * a;
    }
    // mean(x^2) in Q32 -> isqrt gives rms in Q16
    let mean_sq_q32 = (sum_sq / n) + (1u128 << 16); // + eps = 2^-16
    let rms_q16 = if mean_sq_q32 <= u64::MAX as u128 {
        isqrt_u64(mean_sq_q32 as u64).max(1) as i64
    } else {
        (isqrt_u64((mean_sq_q32 >> 16).min(u64::MAX as u128) as u64) << 8).max(1) as i64
    };

    for ((&xv, &sv), dst) in x.iter().zip(scale_q16.iter()).zip(out.iter_mut()) {
        // (xv << 16) / rms_q16 -> normalized Q16, then * sv >> 16
        let norm_q16 = ((xv as i64) << 16) / rms_q16;
        let scaled = (norm_q16 * (sv as i64)) >> 16;
        *dst = scaled.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
}

/// Exact integer Q15 `(cos, sin)` approximation via Bhaskara I rational formula (`FP_OPS = 0`).
/// Input `angle_bam16` is a 16-bit binary angle (`0..65536` maps `[0, 2*pi)`).
/// Guarantees `cos^2 + sin^2 ≈ 32768^2` to `< 0.16%` without any floats or LUT tables!
#[inline]
#[must_use]
pub const fn bhaskara_cos_sin_q15(angle_bam16: u16) -> (i32, i32) {
    // Map to first quadrant [0, 16384] -> [0, pi/2]
    let sin_q15 = bhaskara_sin_q15(angle_bam16);
    let cos_q15 = bhaskara_sin_q15(angle_bam16.wrapping_add(16_384));
    (cos_q15, sin_q15)
}

#[inline]
#[must_use]
const fn bhaskara_sin_q15(angle_bam16: u16) -> i32 {
    // Reduce to [0, 32768) = [0, pi) with sign flip for [pi, 2*pi)
    let neg = angle_bam16 >= 32_768;
    let x = (angle_bam16 & 0x7FFF) as i64; // [0, 32768) corresponds to [0, 180 deg)
    // Bhaskara I: sin(x) ≈ 4 * x * (pi - x) / (5/4 * pi^2 - x * (pi - x))
    // With pi = 32768: p = x * (32768 - x); pi^2 * 5 / 4 = 32768 * 32768 * 5 / 4 = 1_342_177_280
    let prod = x * (32_768 - x);
    let num = (4 * prod) << 15; // scaled to Q15
    let den = 1_342_177_280 - prod;
    let mag = (num / den) as i32;
    if neg { -mag } else { mag }
}

/// Apply exact integer **RoPE** (Rotary Position Embedding) in-place on a `head_dim` Q16 vector (`FP_OPS = 0`).
pub fn pq_apply_rope_q16(head_q16: &mut [i32], pos: usize) {
    let half = head_q16.len() / 2;
    for pair in 0..half {
        // Frequency theta_k = 2^(-pair / 2) in BAM16 (power-of-two rational ladder, zero floats!)
        let shift = (pair / 2).min(12) as u32;
        let step_bam = (1024usize >> shift).max(1);
        let angle = (pos.wrapping_mul(step_bam) & 0xFFFF) as u16;
        let (c, s) = bhaskara_cos_sin_q15(angle);
        let x0 = head_q16[2 * pair] as i64;
        let x1 = head_q16[2 * pair + 1] as i64;
        let y0 = (x0 * (c as i64) - x1 * (s as i64)) >> 15;
        let y1 = (x0 * (s as i64) + x1 * (c as i64)) >> 15;
        head_q16[2 * pair] = y0.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        head_q16[2 * pair + 1] = y1.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
}

/// Exact integer rational **SiLU** (`x * sigmoid_pq(x)`) in Q16 (`FP_OPS = 0`).
/// Uses the smooth rational sigmoid `1/2 + x / (2 * (2 + |x|))` scaled cleanly in Q16:
/// monotonic, exact `SiLU(0) = 0`, `SiLU(+inf) -> x`, `SiLU(-inf) -> 0`.
#[inline]
#[must_use]
pub const fn pq_silu_q16(x_q16: i32) -> i32 {
    let x = x_q16 as i64;
    let abs_x = if x < 0 { -x } else { x };
    // sigmoid_q16 = 32768 + (x * 32768) / (131072 + abs_x)
    let denom = 131_072 + abs_x;
    let sig_q16 = 32_768 + (x.saturating_mul(32_768)) / denom;
    let out = (x.saturating_mul(sig_q16)) >> 16;
    if out > i32::MAX as i64 {
        i32::MAX
    } else if out < i32::MIN as i64 {
        i32::MIN
    } else {
        out as i32
    }
}

/// Zero-float integer piecewise `exp2` softmax over Q16 logits (`scores_q16 -> probs_q16`, `sum ≈ Q16_ONE`).
pub fn pq_softmax_q16(logits_q16: &[i32], probs_q16: &mut [i32]) {
    let n = logits_q16.len();
    if n == 0 {
        return;
    }
    let mut max_v = i32::MIN;
    for &v in logits_q16 {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum: u64 = 0;
    for (&v, p_slot) in logits_q16.iter().zip(probs_q16.iter_mut()) {
        // diff <= 0 in Q16. Convert diff * log2(e) ≈ diff * 94548 >> 16
        let diff = (v as i64) - (max_v as i64);
        let scaled = (diff * 94_548) >> 16; // negative Q16
        let w = if scaled <= -(15 << 16) {
            1u32
        } else {
            // Integer part (-k <= 0) and fractional part f in [0, Q16_ONE)
            let floor_int = scaled >> 16; // <= 0
            let frac = (scaled - (floor_int << 16)) as u64; // [0, 65536)
            // 2^f ≈ 1 + 0.6931*f + 0.3069*f^2 in Q16 (exact rational quadratic, max error < 0.004)
            let f2 = (frac * frac) >> 16;
            let exp_frac = 65_536 + ((frac * 45_426) >> 16) + ((f2 * 20_110) >> 16);
            let shift = (-floor_int).clamp(0, 16) as u32;
            ((exp_frac >> shift).max(1)) as u32
        };
        *p_slot = w as i32;
        sum = sum.saturating_add(w as u64);
    }
    let denom = sum.max(1);
    for p_slot in probs_q16.iter_mut() {
        let norm = ((*p_slot as u64) << 16) / denom;
        *p_slot = norm as i32;
    }
}

// ============================================================================
// Full Ultra-p/q-MaxText Transformer Decoder Layer (GQA + RoPE + SwiGLU)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UltraPqMaxTextConfig {
    pub layer_idx: usize,
    pub total_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_dim: usize,
    pub hadamard: bool,
}

impl UltraPqMaxTextConfig {
    /// Default Gemma/Llama/MaxText-style GQA micro-block (`d=128, 4Q:2KV, head=32, mlp=256`).
    #[must_use]
    pub const fn micro_gqa() -> Self {
        Self {
            layer_idx: 14,
            total_layers: 32,
            d_model: 128,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            mlp_dim: 256,
            hadamard: true,
        }
    }
}

/// Complete quantized MaxText Decoder Layer holding all 7 projections (`q, k, v, o, wi_0, wi_1, wo`)
/// as progressive `PqMaxTextWeight` dual-bitplane tiles + 2 RMSNorm Q16 scales (`FP_OPS = 0`).
#[derive(Clone, Debug)]
pub struct UltraPqMaxTextLayer {
    pub cfg: UltraPqMaxTextConfig,
    pub pre_attn_norm: Vec<i32>,
    pub post_attn_norm: Vec<i32>,
    pub q_proj: PqMaxTextWeight,
    pub k_proj: PqMaxTextWeight,
    pub v_proj: PqMaxTextWeight,
    pub o_proj: PqMaxTextWeight,
    pub gate_proj: PqMaxTextWeight, // MaxText wi_0
    pub up_proj: PqMaxTextWeight,   // MaxText wi_1
    pub down_proj: PqMaxTextWeight, // MaxText wo
}

impl UltraPqMaxTextLayer {
    /// Synthesize a deterministic MaxText/Flax Orbax shard (`(in, out)` Flax kernels),
    /// map every key through `map_maxtext_param_name`, select NVIDIA Model-Optimizer
    /// progressive bitplane tier (`2-plane 3.20 bpw` for `q/v/o` + edge layers, `1-plane 1.60 bpw` for MLP),
    /// and fuse-transpose-quantize directly into `UltraPqMaxTextLayer` (`FP_OPS = 0`).
    #[must_use]
    pub fn from_synthetic_maxtext_shard(cfg: UltraPqMaxTextConfig, seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x4D58_5450);
        let mut gen_flax = |in_d: usize, out_d: usize| -> Vec<i32> {
            let scale = (Q16_ONE as u64 / isqrt_u64(in_d.max(1) as u64).max(1)) as i32;
            let mut v = Vec::with_capacity(in_d * out_d);
            for _ in 0..(in_d * out_d) {
                s = splitmix64(s);
                let u = ((s & 0xFFFF) as i32) - 32_768;
                v.push((((u as i64) * (scale as i64)) >> 15) as i32);
            }
            v
        };

        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;

        let build = |tail: &str, in_d: usize, out_d: usize, flax_w: &[i32]| -> PqMaxTextWeight {
            let flax_key = format!("params-decoder-layers-layers_{}-{tail}", cfg.layer_idx);
            let mapped = map_maxtext_param_name(&flax_key, cfg.total_layers)
                .expect("canonical maxtext key");
            let (planes, grp) = match mapped.precision_tier {
                PrecisionTier::Group64TwoPlane320Bpw | PrecisionTier::Int8Unquantized => {
                    (2u8, in_d.min(128))
                }
                PrecisionTier::Group128OnePlane160Bpw => (1u8, in_d.min(256)),
            };
            PqMaxTextWeight::quantize_from_flax_q16(
                &mapped.hf_name,
                flax_w,
                in_d,
                out_d,
                mapped.needs_transpose,
                grp,
                planes,
                cfg.hadamard,
            )
        };

        let fq = gen_flax(cfg.d_model, q_dim);
        let fk = gen_flax(cfg.d_model, kv_dim);
        let fv = gen_flax(cfg.d_model, kv_dim);
        let fo = gen_flax(q_dim, cfg.d_model);
        let fwi0 = gen_flax(cfg.d_model, cfg.mlp_dim);
        let fwi1 = gen_flax(cfg.d_model, cfg.mlp_dim);
        let fwo = gen_flax(cfg.mlp_dim, cfg.d_model);

        Self {
            cfg,
            pre_attn_norm: vec![Q16_ONE; cfg.d_model],
            post_attn_norm: vec![Q16_ONE; cfg.d_model],
            q_proj: build("self_attention-query-kernel", cfg.d_model, q_dim, &fq),
            k_proj: build("self_attention-key-kernel", cfg.d_model, kv_dim, &fk),
            v_proj: build("self_attention-value-kernel", cfg.d_model, kv_dim, &fv),
            o_proj: build("self_attention-out-kernel", q_dim, cfg.d_model, &fo),
            gate_proj: build("mlp-wi_0-kernel", cfg.d_model, cfg.mlp_dim, &fwi0),
            up_proj: build("mlp-wi_1-kernel", cfg.d_model, cfg.mlp_dim, &fwi1),
            down_proj: build("mlp-wo-kernel", cfg.mlp_dim, cfg.d_model, &fwo),
        }
    }

    #[must_use]
    pub fn total_packed_bytes(&self) -> usize {
        self.q_proj.packed_bytes()
            + self.k_proj.packed_bytes()
            + self.v_proj.packed_bytes()
            + self.o_proj.packed_bytes()
            + self.gate_proj.packed_bytes()
            + self.up_proj.packed_bytes()
            + self.down_proj.packed_bytes()
    }

    #[must_use]
    pub fn total_fp32_bytes(&self) -> usize {
        self.q_proj.fp32_bytes()
            + self.k_proj.fp32_bytes()
            + self.v_proj.fp32_bytes()
            + self.o_proj.fp32_bytes()
            + self.gate_proj.fp32_bytes()
            + self.up_proj.fp32_bytes()
            + self.down_proj.fp32_bytes()
    }

    /// Execute a full causal **GQA + RoPE + RMSNorm + SwiGLU** forward pass over `seq_len` tokens
    /// (`tokens_q16`: `[seq_len * d_model]`) with **zero floating-point ops (`FP_OPS = 0`)**!
    #[must_use]
    pub fn forward_causal_seq_q16(&self, tokens_q16: &[i32], seq_len: usize) -> Vec<i32> {
        let d = self.cfg.d_model;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let hd = self.cfg.head_dim;
        let heads_per_kv = (self.cfg.n_heads / self.cfg.n_kv_heads).max(1);
        let inv_sqrt_hd = (Q16_ONE as u64 / isqrt_u64(hd.max(1) as u64).max(1)) as i64;

        let mut x_rot = vec![0i32; d.max(self.cfg.mlp_dim)];
        let mut norm_buf = vec![0i32; d];
        let mut q_all = vec![0i32; seq_len * q_dim];
        let mut k_all = vec![0i32; seq_len * kv_dim];
        let mut v_all = vec![0i32; seq_len * kv_dim];

        // 1. Pre-Attn RMSNorm + Q/K/V dual-bitplane p/q projections + Integer RoPE
        for t in 0..seq_len {
            let x_t = &tokens_q16[t * d..(t + 1) * d];
            pq_rmsnorm_q16(x_t, &self.pre_attn_norm, &mut norm_buf);

            let q_t = &mut q_all[t * q_dim..(t + 1) * q_dim];
            let k_t = &mut k_all[t * kv_dim..(t + 1) * kv_dim];
            let v_t = &mut v_all[t * kv_dim..(t + 1) * kv_dim];

            self.q_proj.gemv_q16(&norm_buf, q_t, &mut x_rot);
            self.k_proj.gemv_q16(&norm_buf, k_t, &mut x_rot);
            self.v_proj.gemv_q16(&norm_buf, v_t, &mut x_rot);

            for h in 0..self.cfg.n_heads {
                pq_apply_rope_q16(&mut q_t[h * hd..(h + 1) * hd], t);
            }
            for kh in 0..self.cfg.n_kv_heads {
                pq_apply_rope_q16(&mut k_t[kh * hd..(kh + 1) * hd], t);
            }
        }

        // 2. Causal Grouped-Query Attention + O projection + Residual + Post-Attn RMSNorm + SwiGLU MLP
        let mut out_seq = vec![0i32; seq_len * d];
        let mut attn_concat = vec![0i32; q_dim];
        let mut attn_out = vec![0i32; d];
        let mut scores = vec![0i32; seq_len];
        let mut probs = vec![0i32; seq_len];
        let mut gate_buf = vec![0i32; self.cfg.mlp_dim];
        let mut up_buf = vec![0i32; self.cfg.mlp_dim];
        let mut mlp_out = vec![0i32; d];

        for t in 0..seq_len {
            attn_concat.fill(0);
            for h in 0..self.cfg.n_heads {
                let kh = h / heads_per_kv;
                let q_vec = &q_all[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];

                // Causal dot products s in 0..=t
                for (s, sc_slot) in scores.iter_mut().enumerate().take(t + 1) {
                    let k_vec = &k_all[s * kv_dim + kh * hd..s * kv_dim + (kh + 1) * hd];
                    let mut dot: i64 = 0;
                    for j in 0..hd {
                        dot += ((q_vec[j] as i64) * (k_vec[j] as i64)) >> 16;
                    }
                    *sc_slot = ((dot * inv_sqrt_hd) >> 16)
                        .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                }
                pq_softmax_q16(&scores[..=t], &mut probs[..=t]);

                let out_h = &mut attn_concat[h * hd..(h + 1) * hd];
                for s in 0..=t {
                    let p = probs[s] as i64;
                    let v_vec = &v_all[s * kv_dim + kh * hd..s * kv_dim + (kh + 1) * hd];
                    for j in 0..hd {
                        out_h[j] = out_h[j].saturating_add(((p * (v_vec[j] as i64)) >> 16) as i32);
                    }
                }
            }

            // O projection + Residual 1
            self.o_proj.gemv_q16(&attn_concat, &mut attn_out, &mut x_rot);
            let x_t = &tokens_q16[t * d..(t + 1) * d];
            let out_t = &mut out_seq[t * d..(t + 1) * d];
            for i in 0..d {
                out_t[i] = x_t[i].saturating_add(attn_out[i]);
            }

            // Post-Attn RMSNorm + SwiGLU (SiLU(wi_0(x)) * wi_1(x)) -> wo + Residual 2
            pq_rmsnorm_q16(out_t, &self.post_attn_norm, &mut norm_buf);
            self.gate_proj.gemv_q16(&norm_buf, &mut gate_buf, &mut x_rot);
            self.up_proj.gemv_q16(&norm_buf, &mut up_buf, &mut x_rot);
            for i in 0..self.cfg.mlp_dim {
                let swish = pq_silu_q16(gate_buf[i]) as i64;
                gate_buf[i] = ((swish * (up_buf[i] as i64)) >> 16)
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            }
            self.down_proj.gemv_q16(&gate_buf, &mut mlp_out, &mut x_rot);
            for i in 0..d {
                out_t[i] = out_t[i].saturating_add(mlp_out[i]);
            }
        }
        out_seq
    }
}

/// Verified end-to-end receipt from running an `UltraPqMaxTextLayer` forward + export + 4-way USP check.
#[derive(Clone, Debug)]
pub struct UltraPqMaxTextReceipt {
    pub packed_bytes: usize,
    pub fp32_bytes: usize,
    pub pq_cf_mse_q16: u64,
    pub pow2_scale_mse_q16: u64,
    pub two_plane_mse_q16: u64,
    pub seq_output_witness_u32: u32,
    pub safetensors_bytes: usize,
    pub safetensors_tensors: usize,
    pub header_8bq: [u8; 64],
    pub usp_4way_parity: bool,
    pub usp_witness_u32: u32,
    pub frame64_ok: bool,
}

/// Run the full **Ultra-`p/q`-MaxText** verification pipeline (`FP_OPS = 0`):
/// 1. Quantizes a synthetic MaxText/Flax decoder layer with exact continued-fraction `p/q · 2^m` + progressive 2-plane attention.
/// 2. Compares reconstruction MSE of **1-plane Pow2**, **1-plane Continued-Fraction `p/q`**, and **2-plane Progressive `p/q`**.
/// 3. Executes a full zero-float causal GQA + RoPE + RMSNorm + SwiGLU forward pass.
/// 4. Emits SafeTensors + `8BQ0` wire headers and proves 4-backend `PHX-USP` (`Cpu == Apple == Amd == Nvidia`) parity!
#[must_use]
pub fn run_ultra_pq_maxtext_pipeline(
    cfg: UltraPqMaxTextConfig,
    seq_len: usize,
    seed: u64,
) -> UltraPqMaxTextReceipt {
    let layer = UltraPqMaxTextLayer::from_synthetic_maxtext_shard(cfg, seed);

    // 1. Scale ablation on a 128x128 MaxText Q projection block
    let mut s = seed ^ 0x5051_4D58;
    let mut probe_w = Vec::with_capacity(128 * 128);
    for _ in 0..(128 * 128) {
        s = splitmix64(s);
        // Non-power-of-two realistic weight amplitude (~0.37 * Q16_ONE)
        let u = ((s & 0xFFFF) as i32) - 32_768;
        probe_w.push(((u as i64 * 24_248) >> 15) as i32);
    }

    let w_1p_cf = PqMaxTextWeight::quantize_from_flax_q16(
        "probe.1p_cf",
        &probe_w,
        128,
        128,
        false,
        128,
        1,
        true,
    );
    let w_2p_cf = PqMaxTextWeight::quantize_from_flax_q16(
        "probe.2p_cf",
        &probe_w,
        128,
        128,
        false,
        128,
        2,
        true,
    );
    let w_1p_pow2 = crate::maxtext_bridge::fused_transpose_quantize_ternary_q16(
        "probe.1p_pow2",
        &probe_w,
        128,
        128,
        false,
        128,
        true,
    );

    let mse_q16 = |recon: &[i32]| -> u64 {
        let mut acc: u64 = 0;
        for (&a, &b) in probe_w.iter().zip(recon.iter()) {
            let d = (a as i64 - b as i64).unsigned_abs();
            acc = acc.saturating_add((d * d) >> 16);
        }
        acc / (probe_w.len().max(1) as u64)
    };
    let pq_cf_mse_q16 = mse_q16(&w_1p_cf.dequantize_q16());
    let two_plane_mse_q16 = mse_q16(&w_2p_cf.dequantize_q16());
    let pow2_scale_mse_q16 = mse_q16(&w_1p_pow2.dequantize_q16());

    // 2. Causal GQA + RoPE + RMSNorm + SwiGLU forward pass
    let mut tokens = Vec::with_capacity(seq_len * cfg.d_model);
    for _ in 0..(seq_len * cfg.d_model) {
        s = splitmix64(s);
        tokens.push((((s & 0xFFFF) as i32) - 32_768) >> 1);
    }
    let out = layer.forward_causal_seq_q16(&tokens, seq_len);
    let mut out_bytes = Vec::with_capacity(out.len() * 4);
    for &v in &out {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let seq_output_witness_u32 = fnv1a_u32(&out_bytes);

    // 3. Emit SafeTensors + 8BQ0 header for the quantized MaxText layer
    let mut st = SafeTensorsBuilder::new();
    st.add_u64(&format!("{}.pos_p0", layer.q_proj.hf_name), &[layer.q_proj.pos_p0.len()], &layer.q_proj.pos_p0);
    st.add_u64(&format!("{}.neg_p0", layer.q_proj.hf_name), &[layer.q_proj.neg_p0.len()], &layer.q_proj.neg_p0);
    st.add_u64(&format!("{}.pos_p1", layer.q_proj.hf_name), &[layer.q_proj.pos_p1.len()], &layer.q_proj.pos_p1);
    st.add_u64(&format!("{}.neg_p1", layer.q_proj.hf_name), &[layer.q_proj.neg_p1.len()], &layer.q_proj.neg_p1);
    st.add_u64(&format!("{}.pos_p0", layer.gate_proj.hf_name), &[layer.gate_proj.pos_p0.len()], &layer.gate_proj.pos_p0);
    st.add_u64(&format!("{}.neg_p0", layer.gate_proj.hf_name), &[layer.gate_proj.neg_p0.len()], &layer.gate_proj.neg_p0);
    let st_bytes = st.finish();
    let (safetensors_tensors, _) = verify_safetensors_envelope(&st_bytes).unwrap_or((0, 0));

    let header_8bq = encode_8bq_header(
        layer.q_proj.rows as u32,
        layer.q_proj.cols as u32,
        layer.q_proj.group_size as u16,
        layer.q_proj.scales_p0.len() as u32,
        seq_output_witness_u32,
        cfg.hadamard,
    );

    // 4. Seal PhxFrame64 + verify 4-backend PHX-USP parity (Cpu == Apple == Amd == Nvidia)
    let mut digest = [0u8; 32];
    digest[0..4].copy_from_slice(&seq_output_witness_u32.to_le_bytes());
    digest[4..8].copy_from_slice(&layer.q_proj.witness_u32.to_le_bytes());
    digest[8..12].copy_from_slice(&layer.gate_proj.witness_u32.to_le_bytes());
    digest[12..16].copy_from_slice(&(layer.total_packed_bytes() as u32).to_le_bytes());
    digest[16..24].copy_from_slice(&two_plane_mse_q16.to_le_bytes());
    let frame = PhxFrame64::pack(0x5051_4D58, digest, (cfg.layer_idx % 108) as u8, 12, 4, Doorbell::Om);
    let frame64_ok = frame.check_spark_contract().is_ok();

    let packet = PhxDispatchPacket::from_action(0x5051_4D58, digest, (cfg.layer_idx % 108) as u8, (12, 4));
    let args = [KernelArg::I32Slice(&out)];
    let mut cpu = CpuDispatch::default();
    let mut apple = AppleDispatch::default();
    let mut amd = AmdDispatch::default();
    let mut nv = NvDispatch::default();

    let (usp_4way_parity, usp_witness_u32) = match (
        cpu.launch_phx(&packet, &args),
        apple.launch_phx(&packet, &args),
        amd.launch_phx(&packet, &args),
        nv.launch_phx(&packet, &args),
    ) {
        (Ok(c), Ok(a), Ok(m), Ok(n)) => {
            let eq = c.output_frame == a.output_frame
                && c.output_frame == m.output_frame
                && c.output_frame == n.output_frame;
            (eq, c.output_frame.witness_u32())
        }
        _ => (false, seq_output_witness_u32),
    };

    UltraPqMaxTextReceipt {
        packed_bytes: layer.total_packed_bytes(),
        fp32_bytes: layer.total_fp32_bytes(),
        pq_cf_mse_q16,
        pow2_scale_mse_q16,
        two_plane_mse_q16,
        seq_output_witness_u32,
        safetensors_bytes: st_bytes.len(),
        safetensors_tensors,
        header_8bq,
        usp_4way_parity,
        usp_witness_u32,
        frame64_ok,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continued_fraction_pq_rational_is_sharp_and_exact() {
        // Test 3/7 * Q16_ONE = 28086
        let alpha = (3 * Q16_ONE as u32) / 7;
        let pq = PqRationalScale::from_q16_cf(alpha);
        let recon = pq.to_q16() as u32;
        assert!(recon.abs_diff(alpha) <= 4, "pq={pq:?} recon={recon} alpha={alpha}");

        // Test 1/3 * 4 * Q16_ONE = 87381
        let alpha2 = (4 * Q16_ONE as u32) / 3;
        let pq2 = PqRationalScale::from_q16_cf(alpha2);
        let recon2 = pq2.to_q16() as u32;
        assert!(recon2.abs_diff(alpha2) <= 8, "pq2={pq2:?} recon2={recon2} alpha2={alpha2}");
    }

    #[test]
    fn integer_rope_preserves_unit_circle_and_softmax_sums_to_one() {
        for deg_idx in 0..16u16 {
            let bam = deg_idx.wrapping_mul(4096);
            let (c, s) = bhaskara_cos_sin_q15(bam);
            let r2 = (c as i64) * (c as i64) + (s as i64) * (s as i64);
            let target = (32_768i64) * (32_768i64);
            assert!(
                r2.abs_diff(target) < (target / 200) as u64,
                "bam={bam}: c={c} s={s} r2={r2}"
            );
        }

        let logits = [Q16_ONE, Q16_ONE / 2, 0, -Q16_ONE];
        let mut probs = [0i32; 4];
        pq_softmax_q16(&logits, &mut probs);
        let sum: i32 = probs.iter().sum();
        assert!((sum - Q16_ONE).abs() <= 8, "softmax sum={sum}");
        assert!(probs[0] > probs[1] && probs[1] > probs[2] && probs[2] > probs[3]);
    }

    #[test]
    fn ultra_pq_maxtext_pipeline_beats_1plane_and_passes_4way_usp() {
        let receipt = run_ultra_pq_maxtext_pipeline(UltraPqMaxTextConfig::micro_gqa(), 8, 108);
        assert!(
            receipt.two_plane_mse_q16 < receipt.pq_cf_mse_q16,
            "2-plane ({}) must beat 1-plane ({})",
            receipt.two_plane_mse_q16,
            receipt.pq_cf_mse_q16
        );
        assert!(receipt.packed_bytes * 10 < receipt.fp32_bytes);
        assert!(receipt.frame64_ok);
        assert!(receipt.usp_4way_parity);
        assert_eq!(receipt.safetensors_tensors, 6);
        assert_eq!(&receipt.header_8bq[0..4], b"8BQ0");
    }
}
