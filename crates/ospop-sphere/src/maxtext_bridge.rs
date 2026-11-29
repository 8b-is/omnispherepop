//! Sovereign `#![no_std]` MaxText/Orbax → HF/OSPOP parameter mapper,
//! fused stride-transposed Walsh-Hadamard ternary quantizer, and
//! zero-dequantization dual-bitplane (`pos_mask`/`neg_mask`) GEMV (`FP_OPS = 0`).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use ospop_ports::train_collectives::{classify_tensor_precision_tier, PrecisionTier};
use phx_usp::{fnv1a_u32, hadamard_block_i32, Doorbell, PhxFrame64};

use crate::PQScale;

/// Canonical mapped tensor descriptor translating a MaxText/Flax Orbax key
/// to HuggingFace / Omnispherepop naming, transpose flag, and precision tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaxTextMappedKey {
    pub hf_name: String,
    pub layer_idx: usize,
    pub needs_transpose: bool,
    pub precision_tier: PrecisionTier,
}

/// Pure-Rust `#![no_std]` bidirectional-ready `PARAM_MAPPING` for MaxText/Flax checkpoints.
///
/// Examples:
/// - `params-decoder-layers-layers_14-self_attention-query-kernel`
///   → `model.layers.14.self_attn.q_proj.weight` (`needs_transpose: true`)
/// - `params-decoder-layers-layers_3-mlp-wi_0-kernel`
///   → `model.layers.3.mlp.gate_proj.weight` (`needs_transpose: true`)
/// - `params-token_embedder-embedding`
///   → `model.embed_tokens.weight` (`needs_transpose: false`)
#[must_use]
pub fn map_maxtext_param_name(flax_key: &str, total_layers: usize) -> Option<MaxTextMappedKey> {
    if flax_key == "params-token_embedder-embedding" {
        return Some(MaxTextMappedKey {
            hf_name: String::from("model.embed_tokens.weight"),
            layer_idx: 0,
            needs_transpose: false,
            precision_tier: PrecisionTier::Int8Unquantized,
        });
    }
    if flax_key == "params-decoder-decoder_norm-scale" {
        return Some(MaxTextMappedKey {
            hf_name: String::from("model.norm.weight"),
            layer_idx: total_layers.saturating_sub(1),
            needs_transpose: false,
            precision_tier: PrecisionTier::Int8Unquantized,
        });
    }
    if flax_key == "params-decoder-logits_dense-kernel" {
        return Some(MaxTextMappedKey {
            hf_name: String::from("lm_head.weight"),
            layer_idx: total_layers.saturating_sub(1),
            needs_transpose: true,
            precision_tier: PrecisionTier::Int8Unquantized,
        });
    }

    let prefix = "params-decoder-layers-layers_";
    let rest = flax_key.strip_prefix(prefix)?;
    let dash = rest.find('-')?;
    let layer_idx: usize = rest[..dash].parse().ok()?;
    let tail = &rest[dash + 1..];

    let (suffix, needs_transpose) = match tail {
        "self_attention-query-kernel" => ("self_attn.q_proj.weight", true),
        "self_attention-key-kernel" => ("self_attn.k_proj.weight", true),
        "self_attention-value-kernel" => ("self_attn.v_proj.weight", true),
        "self_attention-out-kernel" => ("self_attn.o_proj.weight", true),
        "mlp-wi_0-kernel" => ("mlp.gate_proj.weight", true),
        "mlp-wi_1-kernel" => ("mlp.up_proj.weight", true),
        "mlp-wo-kernel" => ("mlp.down_proj.weight", true),
        "pre_self_attention_layer_norm-scale" => ("input_layernorm.weight", false),
        "post_self_attention_layer_norm-scale" => ("post_attention_layernorm.weight", false),
        _ => return None,
    };

    let hf_name = format!("model.layers.{layer_idx}.{suffix}");
    let precision_tier = classify_tensor_precision_tier(&hf_name, layer_idx, total_layers);
    Some(MaxTextMappedKey {
        hf_name,
        layer_idx,
        needs_transpose,
        precision_tier,
    })
}

/// Dual-bitplane balanced ternary tile (`pos_mask`, `neg_mask` in 64-weight words)
/// paired with exact coprime rational `PQScale` per group — zero FP32/FP16 dequantization!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedTernaryTile {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub hadamard: bool,
    pub pos_words: Vec<u64>,
    pub neg_words: Vec<u64>,
    pub group_scales: Vec<PQScale>,
    pub witness_u32: u32,
}

impl PackedTernaryTile {
    /// Total packed payload bytes (dual bitplanes + 4-byte `PQScale` per group).
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        self.pos_words.len() * 8 + self.neg_words.len() * 8 + self.group_scales.len() * 4
    }

    /// Equivalent FP32 size in bytes (`rows * cols * 4`).
    #[must_use]
    pub fn fp32_bytes(&self) -> usize {
        self.rows * self.cols * 4
    }

    /// Non-zero trit count computed in `O(words)` using hardware `count_ones()` (hoisted popcnt).
    #[must_use]
    pub fn nonzero_trits(&self) -> usize {
        let mut nz = 0usize;
        for (&p, &n) in self.pos_words.iter().zip(self.neg_words.iter()) {
            nz += (p | n).count_ones() as usize;
        }
        nz
    }

    /// Emit a 64-byte `PhxFrame64` witness sealing this quantized tile.
    #[must_use]
    pub fn seal_phx_frame64(&self, mala_step: u8) -> PhxFrame64 {
        let mut digest = [0u8; 32];
        let w_bytes = self.witness_u32.to_le_bytes();
        let r_bytes = (self.rows as u32).to_le_bytes();
        let c_bytes = (self.cols as u32).to_le_bytes();
        let g_bytes = (self.group_size as u32).to_le_bytes();
        digest[0..4].copy_from_slice(&w_bytes);
        digest[4..8].copy_from_slice(&r_bytes);
        digest[8..12].copy_from_slice(&c_bytes);
        digest[12..16].copy_from_slice(&g_bytes);
        digest[16..20].copy_from_slice(&(self.nonzero_trits() as u32).to_le_bytes());
        digest[20..24].copy_from_slice(&(self.packed_bytes() as u32).to_le_bytes());
        digest[24..28].copy_from_slice(&fnv1a_u32(self.name.as_bytes()).to_le_bytes());
        digest[28..32].copy_from_slice(&(u32::from(self.hadamard)).to_le_bytes());
        PhxFrame64::pack(0x4D58_5451, digest, mala_step, 10, 6, Doorbell::Om)
    }

    /// Export raw `i8` ternary tensor (`{-1, 0, +1}`) for SafeTensors `I8` serialization.
    #[must_use]
    pub fn unpack_trits_i8(&self) -> Vec<i8> {
        let total = self.rows * self.cols;
        let mut out = vec![0i8; total];
        for (idx, slot) in out.iter_mut().enumerate() {
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if (self.pos_words[word] & bit) != 0 {
                *slot = 1;
            } else if (self.neg_words[word] & bit) != 0 {
                *slot = -1;
            }
        }
        out
    }

    /// Reconstruct approximate Q16 weights (`rows * cols`) for verification / MSE scoring.
    #[must_use]
    pub fn dequantize_q16(&self) -> Vec<i32> {
        let total = self.rows * self.cols;
        let mut out = vec![0i32; total];
        let mut grp = 0usize;
        let mut idx = 0usize;
        while idx < total {
            let end = (idx + self.group_size).min(total);
            let scale_q16 = self.group_scales[grp].to_q16();
            for (j, slot) in out.iter_mut().enumerate().take(end).skip(idx) {
                let word = j >> 6;
                let bit = 1u64 << (j & 63);
                if (self.pos_words[word] & bit) != 0 {
                    *slot = scale_q16;
                } else if (self.neg_words[word] & bit) != 0 {
                    *slot = -scale_q16;
                }
            }
            if self.hadamard && (end - idx).is_power_of_two() {
                // Orthogonal WHT is self-inverse: H^T = H
                hadamard_block_i32(&mut out[idx..end], end - idx);
            }
            idx = end;
            grp += 1;
        }
        out
    }
}

/// **Novel Fused Step 1+2 Kernel (`FP_OPS = 0`):**
/// Directly reads a MaxText/Flax `(in_dim, out_dim)` Q16 weight matrix via strided transpose
/// into `(out_dim, in_dim)` (when `transpose == true`), applies optional in-place integer
/// Walsh-Hadamard rotation on a single tiny `group_size` scratch buffer (zero full-matrix copy!),
/// computes exact mean-abs threshold (`7/10 * mean(|w|)`), and packs dual bitplanes + `PQScale`.
#[must_use]
pub fn fused_transpose_quantize_ternary_q16(
    name: &str,
    flax_weights_q16: &[i32],
    in_dim: usize,
    out_dim: usize,
    transpose: bool,
    group_size: usize,
    hadamard: bool,
) -> PackedTernaryTile {
    let rows = if transpose { out_dim } else { in_dim };
    let cols = if transpose { in_dim } else { out_dim };
    let total = rows * cols;
    let g = group_size.max(1);
    let n_words = total.div_ceil(64);
    let n_groups = total.div_ceil(g);

    let mut pos_words = vec![0u64; n_words];
    let mut neg_words = vec![0u64; n_words];
    let mut group_scales = Vec::with_capacity(n_groups);
    let mut scratch = vec![0i32; g];

    let mut flat = 0usize;
    while flat < total {
        let len = (total - flat).min(g);
        // Single-pass strided gather directly from Flax (in, out) -> HF (out, in)
        for (k, dst) in scratch.iter_mut().enumerate().take(len) {
            let idx = flat + k;
            let r = idx / cols;
            let c = idx % cols;
            let src_idx = if transpose {
                // Target (out_r, in_c) reads Flax (in_c, out_r)
                c * out_dim + r
            } else {
                idx
            };
            *dst = flax_weights_q16[src_idx];
        }

        if hadamard && len.is_power_of_two() {
            hadamard_block_i32(&mut scratch[..len], len);
        }

        // Exact integer mean(|w|) and delta threshold = 7/10 * mean(|w|) (BitNet b1.58 optimal)
        let mut abs_sum: u64 = 0;
        for &v in &scratch[..len] {
            abs_sum = abs_sum.saturating_add(v.unsigned_abs() as u64);
        }
        let mean_abs = abs_sum / (len as u64);
        let thresh = (mean_abs * 7) / 10;

        let mut nz_abs_sum: u64 = 0;
        let mut nz_count: u64 = 0;

        for (k, &v) in scratch[..len].iter().enumerate() {
            let mag = v.unsigned_abs() as u64;
            if mag > thresh {
                let idx = flat + k;
                let word = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if v > 0 {
                    pos_words[word] |= bit;
                } else {
                    neg_words[word] |= bit;
                }
                nz_abs_sum = nz_abs_sum.saturating_add(mag);
                nz_count += 1;
            }
        }

        let alpha_q16 = nz_abs_sum
            .checked_div(nz_count)
            .unwrap_or(mean_abs)
            .min(u32::MAX as u64) as u32;
        group_scales.push(PQScale::from_q16(alpha_q16));
        flat += len;
    }

    // Compute canonical FNV-1a witness over packed bitplanes & scales
    let mut witness_buf = Vec::with_capacity(pos_words.len() * 8 + neg_words.len() * 8 + 16);
    for &w in &pos_words {
        witness_buf.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &neg_words {
        witness_buf.extend_from_slice(&w.to_le_bytes());
    }
    for s in &group_scales {
        witness_buf.extend_from_slice(&s.p_num.to_le_bytes());
        witness_buf.push(s.q_shift);
    }
    let witness_u32 = fnv1a_u32(&witness_buf);

    PackedTernaryTile {
        name: name.to_string(),
        rows,
        cols,
        group_size: g,
        hadamard,
        pos_words,
        neg_words,
        group_scales,
        witness_u32,
    }
}

/// **Zero-Dequantization Bitplane Ternary GEMV (`y = W_ternary * x`, `FP_OPS = 0`):**
/// Directly computes `y[r] = sum_g PQScale_g * (sum_{pos} x_j - sum_{neg} x_j)` without
/// ever expanding weights back to FP32/FP16!
/// If `tile.hadamard` is true and `cols == group_size` (power of 2), rotates `x` in a
/// single stack/reused slice by the identical orthogonal `hadamard_block_i32` (`(W H)(H^T x) = W x`).
pub fn ternary_bitplane_gemv_q16(
    tile: &PackedTernaryTile,
    x_q16: &[i32],
    y_q16: &mut [i32],
    x_rot_scratch: &mut [i32],
) {
    debug_assert_eq!(x_q16.len(), tile.cols);
    debug_assert_eq!(y_q16.len(), tile.rows);

    let x_eff: &[i32] = if tile.hadamard && tile.cols.is_power_of_two() && tile.group_size == tile.cols
    {
        x_rot_scratch[..tile.cols].copy_from_slice(x_q16);
        hadamard_block_i32(&mut x_rot_scratch[..tile.cols], tile.cols);
        &x_rot_scratch[..tile.cols]
    } else {
        x_q16
    };

    let g = tile.group_size;
    for (r, y_slot) in y_q16.iter_mut().enumerate().take(tile.rows) {
        let row_base = r * tile.cols;
        let mut row_acc_q16: i64 = 0;

        let mut c = 0usize;
        while c < tile.cols {
            let flat = row_base + c;
            let grp = flat / g;
            let grp_rem = g - (flat % g);
            let span = grp_rem.min(tile.cols - c);

            let mut dot: i64 = 0;
            for k in 0..span {
                let idx = flat + k;
                let word = idx >> 6;
                let bit = 1u64 << (idx & 63);
                let xv = x_eff[c + k] as i64;
                if (tile.pos_words[word] & bit) != 0 {
                    dot += xv;
                } else if (tile.neg_words[word] & bit) != 0 {
                    dot -= xv;
                }
            }
            // Scale by exact coprime PQ rational: dot (Q16) * (p_num / 2^q_shift) -> Q16!
            row_acc_q16 += tile.group_scales[grp].apply_i64(dot);
            c += span;
        }
        *y_slot = row_acc_q16.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
}
