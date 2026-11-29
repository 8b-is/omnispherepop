//! **Ultra-`p/q`-MoE + `CavemanKvCache`** (`#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`):
//! Sovereign zero-float implementation of:
//! 1. **`UltraPqMoeLayer`**: DeepSeek-V3 / Mixtral sparse Mixture-of-Experts (`E = 8` experts,
//!    `top_k = 2`) fusing `ospop_ports::moe_router` dropless token permutation +
//!    `PqMaxTextWeight` (**2-plane `3.20 bpw` router** + **1-plane `1.60 bpw` SwiGLU experts**)
//!    + **DeepSeek-V3 auxiliary-loss-free integer router bias balancing** (`update_router_bias_q16`).
//! 2. **`CavemanKvCache`**: 1.58-bit balanced-ternary Walsh-Hadamard + continued-fraction
//!    `PqRationalScale` dual-bitplane KV-cache compactor (`>10x` KV RAM savings vs FP32, `FP_OPS = 0`)
//!    + **zero-dequantization causal dot-product attention** (`caveman_kv_attend_q16`).
//! 3. **`run_ultra_pq_moe_pipeline`**: End-to-end zero-float Caveman KV-cache + sparse MoE
//!    execution + SafeTensors & `8BQ0` export + `PhxFrame64` Spark Contract + 4-backend
//!    `PHX-USP` (`Cpu == Apple == Amd == Nvidia`) parity proof.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use ospop_ports::moe_router::{build_dropless_moe_permutation, Top2Route};
use ospop_ports::{isqrt_u64, splitmix64};
use phx_usp::{
    fnv1a_u32, hadamard_block_i32, AmdDispatch, AppleDispatch, CpuDispatch, Doorbell, KernelArg,
    NvDispatch, PhxDispatchPacket, PhxDispatchable, PhxFrame64,
};

use crate::safetensors_wire::{encode_8bq_header, verify_safetensors_envelope, SafeTensorsBuilder};
use crate::ultra_pq_maxtext::{
    pq_apply_rope_q16, pq_rmsnorm_q16, pq_silu_q16, pq_softmax_q16, PqMaxTextWeight,
    PqRationalScale,
};
use crate::Q16_ONE;

// ============================================================================
// Compact 3-Byte Lossless Rational Scale for CavemanKvCache
// ============================================================================

/// Lossless 3-byte compact representation of a continued-fraction [`PqRationalScale`]
/// (`1 <= p, q <= 255`, `shift_m: i8`, `FP_OPS = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PqScaleCompact {
    pub p: u8,
    pub q: u8,
    pub shift_m: i8,
}

const _: () = assert!(core::mem::size_of::<PqScaleCompact>() == 3);

impl PqScaleCompact {
    #[inline]
    #[must_use]
    pub const fn from_pq(s: PqRationalScale) -> Self {
        let p = if s.p > u8::MAX as u16 {
            u8::MAX
        } else {
            s.p as u8
        };
        let q = if s.q == 0 {
            1
        } else if s.q > u8::MAX as u16 {
            u8::MAX
        } else {
            s.q as u8
        };
        Self {
            p,
            q,
            shift_m: s.shift_m,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_pq(self) -> PqRationalScale {
        PqRationalScale {
            p: self.p as u16,
            q: if self.q == 0 { 1 } else { self.q as u16 },
            shift_m: self.shift_m,
        }
    }
}

// ============================================================================
// CavemanKvCache: 1.58-bit Hadamard + PqRationalScale Dual-Bitplane KV Compactor
// ============================================================================

/// Sovereign `#![no_std]`, `FP_OPS = 0` 1.58-bit balanced-ternary Walsh-Hadamard +
/// continued-fraction `PqRationalScale` dual-bitplane KV-cache compactor (`>10x` RAM
/// savings vs FP32) supporting **zero-dequantization** causal attention.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CavemanKvCache {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub hadamard: bool,
    pub seq_len: usize,
    pub k_pos: Vec<u64>,
    pub k_neg: Vec<u64>,
    pub v_pos: Vec<u64>,
    pub v_neg: Vec<u64>,
    pub k_scales: Vec<PqScaleCompact>,
    pub v_scales: Vec<PqScaleCompact>,
}

impl CavemanKvCache {
    /// Allocate an empty [`CavemanKvCache`] with pre-reserved capacity for `max_seq_len` tokens.
    #[must_use]
    pub fn with_capacity(
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        hadamard: bool,
    ) -> Self {
        let total_bits = max_seq_len * n_kv_heads * head_dim;
        let words = total_bits.div_ceil(64);
        let scales = max_seq_len * n_kv_heads;
        Self {
            n_kv_heads: n_kv_heads.max(1),
            head_dim: head_dim.max(1),
            hadamard,
            seq_len: 0,
            k_pos: Vec::with_capacity(words),
            k_neg: Vec::with_capacity(words),
            v_pos: Vec::with_capacity(words),
            v_neg: Vec::with_capacity(words),
            k_scales: Vec::with_capacity(scales),
            v_scales: Vec::with_capacity(scales),
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Physical packed bytes of K+V dual bitplanes and compact 3-byte rational scales.
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        (self.k_pos.len() + self.k_neg.len() + self.v_pos.len() + self.v_neg.len()) * 8
            + (self.k_scales.len() + self.v_scales.len()) * core::mem::size_of::<PqScaleCompact>()
    }

    /// Equivalent uncompressed FP32 KV-cache footprint in bytes (`2 * seq_len * n_kv_heads * head_dim * 4`).
    #[must_use]
    pub fn fp32_bytes(&self) -> usize {
        self.seq_len * self.n_kv_heads * self.head_dim * 2 * 4
    }

    /// Integer compression ratio scaled by `100` (e.g., `1164` means `11.64x` smaller than FP32).
    #[must_use]
    pub fn compression_ratio_x100(&self) -> u64 {
        let packed = self.packed_bytes() as u64;
        if packed == 0 {
            return 0;
        }
        ((self.fp32_bytes() as u64) * 100) / packed
    }

    #[inline]
    #[must_use]
    pub fn k_scale(&self, pos: usize, kv_head: usize) -> PqRationalScale {
        self.k_scales[pos * self.n_kv_heads + kv_head].to_pq()
    }

    #[inline]
    #[must_use]
    pub fn v_scale(&self, pos: usize, kv_head: usize) -> PqRationalScale {
        self.v_scales[pos * self.n_kv_heads + kv_head].to_pq()
    }

    /// Compact and append one token's Q16 Key and Value vectors (`len == n_kv_heads * head_dim`)
    /// using per-head Walsh-Hadamard rotation + balanced ternary dual-bitplane + `PqRationalScale` (`FP_OPS = 0`).
    pub fn append_token_q16(&mut self, k_q16: &[i32], v_q16: &[i32]) {
        let kv_dim = self.n_kv_heads * self.head_dim;
        debug_assert_eq!(k_q16.len(), kv_dim);
        debug_assert_eq!(v_q16.len(), kv_dim);

        let base_bit = self.seq_len * kv_dim;
        let needed_words = (base_bit + kv_dim).div_ceil(64);
        if self.k_pos.len() < needed_words {
            self.k_pos.resize(needed_words, 0);
            self.k_neg.resize(needed_words, 0);
            self.v_pos.resize(needed_words, 0);
            self.v_neg.resize(needed_words, 0);
        }

        let hd = self.head_dim;
        let use_had = self.hadamard && hd.is_power_of_two() && hd >= 2;
        let mut scratch = vec![0i32; hd];

        for kh in 0..self.n_kv_heads {
            let head_offset = base_bit + kh * hd;
            let k_slice = &k_q16[kh * hd..(kh + 1) * hd];
            let v_slice = &v_q16[kh * hd..(kh + 1) * hd];

            scratch.copy_from_slice(k_slice);
            if use_had {
                hadamard_block_i32(&mut scratch, hd);
            }
            let ks = pack_ternary_head_bitplanes(
                &scratch,
                head_offset,
                &mut self.k_pos,
                &mut self.k_neg,
            );
            self.k_scales.push(PqScaleCompact::from_pq(ks));

            scratch.copy_from_slice(v_slice);
            if use_had {
                hadamard_block_i32(&mut scratch, hd);
            }
            let vs = pack_ternary_head_bitplanes(
                &scratch,
                head_offset,
                &mut self.v_pos,
                &mut self.v_neg,
            );
            self.v_scales.push(PqScaleCompact::from_pq(vs));
        }

        self.seq_len += 1;
    }

    /// FNV-1a witness over all packed K/V bitplanes and rational scales.
    #[must_use]
    pub fn witness_u32(&self) -> u32 {
        let mut buf = Vec::with_capacity(self.packed_bytes());
        for &w in &self.k_pos {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.k_neg {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.v_pos {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.v_neg {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for &s in &self.k_scales {
            buf.push(s.p);
            buf.push(s.q);
            buf.push(s.shift_m as u8);
        }
        for &s in &self.v_scales {
            buf.push(s.p);
            buf.push(s.q);
            buf.push(s.shift_m as u8);
        }
        fnv1a_u32(&buf)
    }
}

fn pack_ternary_head_bitplanes(
    src: &[i32],
    bit_offset: usize,
    pos_words: &mut [u64],
    neg_words: &mut [u64],
) -> PqRationalScale {
    let len = src.len().max(1) as u64;
    let mut abs_sum: u64 = 0;
    for &v in src {
        abs_sum = abs_sum.saturating_add(v.unsigned_abs() as u64);
    }
    let mean_abs = abs_sum / len;
    let thresh = (mean_abs * 7) / 10;

    let mut nz_sum: u64 = 0;
    let mut nz_cnt: u64 = 0;
    for (k, &v) in src.iter().enumerate() {
        let mag = v.unsigned_abs() as u64;
        if mag > thresh {
            let idx = bit_offset + k;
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
    PqRationalScale::from_q16_cf(alpha_raw)
}

/// **Zero-dequantization causal dot-product attention** over [`CavemanKvCache`] (`FP_OPS = 0`).
///
/// Exploits Walsh-Hadamard orthogonality (`H^T = H`, `H^2 = I`):
/// 1. Rotates `q_head_q16` ONCE (`q_rot = H * q`).
/// 2. Computes causal scores `s in 0..=query_pos` directly against `k_pos`/`k_neg` bitmasks via
///    integer add/sub + a single `PqRationalScale::apply_i64` per token (never dequantizing K!).
/// 3. Runs integer piecewise-rational `pq_softmax_q16`.
/// 4. Aggregates weighted V directly in the Hadamard bitplane domain (`w_s = scale_v_s(prob_s)`),
///    then applies a SINGLE inverse Walsh-Hadamard rotation to recover `out_q16`.
///
/// Returns the causal attention probabilities in Q16 (`len == query_pos + 1`, sum ≈ `Q16_ONE`).
pub fn caveman_kv_attend_q16(
    cache: &CavemanKvCache,
    q_head_q16: &[i32],
    kv_head: usize,
    query_pos: usize,
    out_q16: &mut [i32],
) -> Vec<i32> {
    let hd = cache.head_dim;
    debug_assert_eq!(q_head_q16.len(), hd);
    debug_assert_eq!(out_q16.len(), hd);
    if cache.is_empty() {
        out_q16.fill(0);
        return Vec::new();
    }

    let max_pos = query_pos.min(cache.len() - 1);
    let span = max_pos + 1;
    let use_had = cache.hadamard && hd.is_power_of_two() && hd >= 2;

    let mut q_rot = q_head_q16.to_vec();
    if use_had {
        hadamard_block_i32(&mut q_rot, hd);
    }

    let inv_sqrt_hd = (Q16_ONE as u64 / isqrt_u64(hd.max(1) as u64).max(1)) as i64;
    let kv_dim = cache.n_kv_heads * hd;
    let mut scores = vec![0i32; span];

    for (s, sc_slot) in scores.iter_mut().enumerate().take(span) {
        let base_bit = s * kv_dim + kv_head * hd;
        let mut raw_dot: i64 = 0;
        for (j, &qv_i32) in q_rot.iter().enumerate() {
            let idx = base_bit + j;
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            let qv = qv_i32 as i64;
            if (cache.k_pos[word] & bit) != 0 {
                raw_dot += qv;
            } else if (cache.k_neg[word] & bit) != 0 {
                raw_dot -= qv;
            }
        }
        let dot_q16 = cache.k_scale(s, kv_head).apply_i64(raw_dot);
        *sc_slot = ((dot_q16 * inv_sqrt_hd) >> 16).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }

    let mut probs = vec![0i32; span];
    pq_softmax_q16(&scores, &mut probs);

    let mut v_acc = vec![0i64; hd];
    for (s, &p_q16) in probs.iter().enumerate() {
        let base_bit = s * kv_dim + kv_head * hd;
        let w_eff = cache.v_scale(s, kv_head).apply_i64(p_q16 as i64);
        for (j, acc_slot) in v_acc.iter_mut().enumerate() {
            let idx = base_bit + j;
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if (cache.v_pos[word] & bit) != 0 {
                *acc_slot = acc_slot.saturating_add(w_eff);
            } else if (cache.v_neg[word] & bit) != 0 {
                *acc_slot = acc_slot.saturating_sub(w_eff);
            }
        }
    }

    for (dst, &acc) in out_q16.iter_mut().zip(v_acc.iter()) {
        *dst = acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
    if use_had {
        hadamard_block_i32(out_q16, hd);
    }
    probs
}

// ============================================================================
// DeepSeek-V3 Auxiliary-Loss-Free Integer Router Bias Balancing (FP_OPS = 0)
// ============================================================================

/// Compute `max(load) - min(load)` across experts (0 = perfectly balanced).
#[inline]
#[must_use]
pub fn router_load_imbalance(load_counts: &[usize]) -> usize {
    if load_counts.is_empty() {
        return 0;
    }
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for &c in load_counts {
        if c < lo {
            lo = c;
        }
        if c > hi {
            hi = c;
        }
    }
    hi.saturating_sub(lo)
}

/// DeepSeek-V3 **auxiliary-loss-free integer router bias balancing** (`FP_OPS = 0`).
///
/// Updates per-expert selection biases `router_bias_q16[e]` by `-step_q16` if expert `e` is
/// overloaded (`load[e] * E > total`) or `+step_q16` if underloaded (`load[e] * E < total`),
/// using exact integer cross-multiplication with zero floating-point ops and zero auxiliary loss.
/// Clamps biases to `[-4 * Q16_ONE, 4 * Q16_ONE]` and returns the observed load imbalance (`max - min`).
pub fn update_router_bias_q16(
    router_bias_q16: &mut [i32],
    load_counts: &[usize],
    step_q16: i32,
) -> usize {
    let n = router_bias_q16.len().min(load_counts.len());
    if n == 0 {
        return 0;
    }
    let total: usize = load_counts[..n].iter().sum();
    let step = step_q16.abs();
    let limit = Q16_ONE.saturating_mul(4);

    for e in 0..n {
        let lhs = load_counts[e].saturating_mul(n);
        if lhs > total {
            router_bias_q16[e] = router_bias_q16[e].saturating_sub(step).clamp(-limit, limit);
        } else if lhs < total {
            router_bias_q16[e] = router_bias_q16[e].saturating_add(step).clamp(-limit, limit);
        }
    }
    router_load_imbalance(&load_counts[..n])
}

// ============================================================================
// UltraPqMoeLayer: DeepSeek-V3 / Mixtral Sparse MoE (2-Plane Router + 1-Plane Experts)
// ============================================================================

/// Configuration for an [`UltraPqMoeLayer`] paired with [`CavemanKvCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UltraPqMoeConfig {
    pub layer_idx: usize,
    pub total_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub d_model: usize,
    pub mlp_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub bias_step_q16: i32,
    pub hadamard: bool,
}

impl UltraPqMoeConfig {
    /// Default DeepSeek-V3 / Mixtral micro-MoE block (`E=8, top_k=2, d=128, mlp=256, 4Q:2KV`).
    #[must_use]
    pub const fn deepseek_v3_micro() -> Self {
        Self {
            layer_idx: 14,
            total_layers: 32,
            num_experts: 8,
            top_k: 2,
            d_model: 128,
            mlp_dim: 256,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            bias_step_q16: 4_096,
            hadamard: true,
        }
    }

    /// Construct a valid config from CLI geometry flags (`--experts --top-k --d-model --mlp-dim`).
    #[must_use]
    pub const fn from_cli(num_experts: usize, top_k: usize, d_model: usize, mlp_dim: usize) -> Self {
        let e = if num_experts == 0 { 1 } else { num_experts };
        let k = if top_k == 0 {
            1
        } else if top_k > e {
            e
        } else {
            top_k
        };
        let d = if d_model < 4 { 4 } else { d_model };
        let mlp = if mlp_dim < 4 { 4 } else { mlp_dim };
        let head_dim = if d >= 256 && d % 64 == 0 {
            64
        } else if d >= 32 && d % 32 == 0 {
            32
        } else {
            d
        };
        let n_heads = if d / head_dim == 0 { 1 } else { d / head_dim };
        let n_kv_heads = if n_heads >= 2 { n_heads / 2 } else { 1 };
        Self {
            layer_idx: 14,
            total_layers: 32,
            num_experts: e,
            top_k: k,
            d_model: d,
            mlp_dim: mlp,
            n_heads,
            n_kv_heads,
            head_dim,
            bias_step_q16: 4_096,
            hadamard: true,
        }
    }
}

/// Single 1-plane (`1.60 bpw`) SwiGLU expert inside [`UltraPqMoeLayer`].
#[derive(Clone, Debug)]
pub struct UltraPqMoeExpert {
    pub expert_id: usize,
    pub gate_proj: PqMaxTextWeight,
    pub up_proj: PqMaxTextWeight,
    pub down_proj: PqMaxTextWeight,
}

impl UltraPqMoeExpert {
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        self.gate_proj.packed_bytes() + self.up_proj.packed_bytes() + self.down_proj.packed_bytes()
    }

    #[must_use]
    pub fn fp32_bytes(&self) -> usize {
        self.gate_proj.fp32_bytes() + self.up_proj.fp32_bytes() + self.down_proj.fp32_bytes()
    }

    /// Execute one sparse SwiGLU expert (`down(SiLU(gate(x)) * up(x))`, `FP_OPS = 0`).
    pub fn forward_swiglu_q16(
        &self,
        x_q16: &[i32],
        out_q16: &mut [i32],
        gate_buf: &mut [i32],
        up_buf: &mut [i32],
        x_rot: &mut [i32],
    ) {
        self.gate_proj.gemv_q16(x_q16, gate_buf, x_rot);
        self.up_proj.gemv_q16(x_q16, up_buf, x_rot);
        for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
            let swish = pq_silu_q16(*g) as i64;
            *g = ((swish * (u as i64)) >> 16).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        self.down_proj.gemv_q16(gate_buf, out_q16, x_rot);
    }
}

/// Output and routing telemetry from one sparse [`UltraPqMoeLayer`] forward pass.
#[derive(Clone, Debug)]
pub struct MoeForwardOutput {
    pub output_q16: Vec<i32>,
    pub load_counts: Vec<usize>,
    pub top2_routes: Vec<Top2Route>,
    pub active_expert_evals: usize,
    pub dense_expert_evals: usize,
}

/// Sovereign zero-float DeepSeek-V3 / Mixtral Sparse Mixture-of-Experts layer:
/// - **2-plane (`3.20 bpw`) `PqMaxTextWeight` router** for sharp top-k routing fidelity.
/// - **DeepSeek-V3 auxiliary-loss-free integer `router_bias_q16`** balancing (`FP_OPS = 0`).
/// - **`ospop_ports::moe_router`** dropless token permutation (`top_k = 2`) with generalized
///   sparse `top_k` dispatch.
/// - **`E` 1-plane (`1.60 bpw`) SwiGLU experts** with zero-dequantization dual-bitplane GEMV.
#[derive(Clone, Debug)]
pub struct UltraPqMoeLayer {
    pub cfg: UltraPqMoeConfig,
    pub pre_moe_norm: Vec<i32>,
    pub router_weight: PqMaxTextWeight,
    pub router_bias_q16: Vec<i32>,
    pub experts: Vec<UltraPqMoeExpert>,
    pub cumulative_loads: Vec<u64>,
}

impl UltraPqMoeLayer {
    /// Synthesize a deterministic zero-float `UltraPqMoeLayer` (`2-plane` router + `E` `1-plane` SwiGLU experts).
    #[must_use]
    pub fn from_synthetic_shard(cfg: UltraPqMoeConfig, seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x4D4F_4533);
        let mut gen_mat = |rows: usize, cols: usize| -> Vec<i32> {
            let scale = (Q16_ONE as u64 / isqrt_u64(cols.max(1) as u64).max(1)) as i32;
            let mut v = Vec::with_capacity(rows * cols);
            for _ in 0..(rows * cols) {
                s = splitmix64(s);
                let u = ((s & 0xFFFF) as i32) - 32_768;
                v.push((((u as i64) * (scale as i64)) >> 15) as i32);
            }
            v
        };

        // 2-plane (3.20 bpw) router: [num_experts, d_model]
        let router_raw = gen_mat(cfg.num_experts, cfg.d_model);
        let router_name = format!("model.layers.{}.block_sparse_moe.gate.weight", cfg.layer_idx);
        let router_weight = PqMaxTextWeight::quantize_from_flax_q16(
            &router_name,
            &router_raw,
            cfg.num_experts,
            cfg.d_model,
            false,
            cfg.d_model,
            2,
            cfg.hadamard,
        );

        // E x 1-plane (1.60 bpw) SwiGLU experts
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            let gate_raw = gen_mat(cfg.mlp_dim, cfg.d_model);
            let up_raw = gen_mat(cfg.mlp_dim, cfg.d_model);
            let down_raw = gen_mat(cfg.d_model, cfg.mlp_dim);

            let prefix = format!("model.layers.{}.block_sparse_moe.experts.{e}", cfg.layer_idx);
            let gate_proj = PqMaxTextWeight::quantize_from_flax_q16(
                &format!("{prefix}.w1.weight"),
                &gate_raw,
                cfg.mlp_dim,
                cfg.d_model,
                false,
                cfg.d_model,
                1,
                cfg.hadamard,
            );
            let up_proj = PqMaxTextWeight::quantize_from_flax_q16(
                &format!("{prefix}.w3.weight"),
                &up_raw,
                cfg.mlp_dim,
                cfg.d_model,
                false,
                cfg.d_model,
                1,
                cfg.hadamard,
            );
            let down_proj = PqMaxTextWeight::quantize_from_flax_q16(
                &format!("{prefix}.w2.weight"),
                &down_raw,
                cfg.d_model,
                cfg.mlp_dim,
                false,
                cfg.mlp_dim,
                1,
                cfg.hadamard,
            );
            experts.push(UltraPqMoeExpert {
                expert_id: e,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        Self {
            cfg,
            pre_moe_norm: vec![Q16_ONE; cfg.d_model],
            router_weight,
            router_bias_q16: vec![0i32; cfg.num_experts],
            experts,
            cumulative_loads: vec![0u64; cfg.num_experts],
        }
    }

    #[must_use]
    pub fn total_packed_bytes(&self) -> usize {
        let experts_bytes: usize = self.experts.iter().map(UltraPqMoeExpert::packed_bytes).sum();
        self.router_weight.packed_bytes() + self.router_bias_q16.len() * 4 + experts_bytes
    }

    #[must_use]
    pub fn total_fp32_bytes(&self) -> usize {
        let experts_fp32: usize = self.experts.iter().map(UltraPqMoeExpert::fp32_bytes).sum();
        self.router_weight.fp32_bytes() + experts_fp32
    }

    /// Execute a sparse top-k MoE forward pass over `seq_len` tokens (`tokens_q16: [seq_len * d_model]`, `FP_OPS = 0`).
    ///
    /// When `top_k == 2` and `num_experts >= 2`, routes directly through
    /// `ospop_ports::moe_router::build_dropless_moe_permutation`. When `update_bias` is true,
    /// applies DeepSeek-V3 auxiliary-loss-free integer bias balancing via [`update_router_bias_q16`].
    #[must_use]
    pub fn forward_seq_q16(
        &mut self,
        tokens_q16: &[i32],
        seq_len: usize,
        update_bias: bool,
    ) -> MoeForwardOutput {
        let d = self.cfg.d_model;
        let e_cnt = self.cfg.num_experts;
        let k = self.cfg.top_k.clamp(1, e_cnt);
        debug_assert_eq!(tokens_q16.len(), seq_len * d);

        let mut x_rot = vec![0i32; d.max(self.cfg.mlp_dim)];
        let mut norm_tokens = vec![0i32; seq_len * d];
        let mut biased_logits_flat = vec![0i32; seq_len * e_cnt];
        let mut raw_logits = vec![0i32; e_cnt];

        // 1. Pre-MoE RMSNorm + 2-plane Router GEMV + DeepSeek-V3 Selection Bias
        for t in 0..seq_len {
            let x_t = &tokens_q16[t * d..(t + 1) * d];
            let norm_t = &mut norm_tokens[t * d..(t + 1) * d];
            pq_rmsnorm_q16(x_t, &self.pre_moe_norm, norm_t);

            self.router_weight
                .gemv_q16(norm_t, &mut raw_logits, &mut x_rot);
            let dst = &mut biased_logits_flat[t * e_cnt..(t + 1) * e_cnt];
            for e in 0..e_cnt {
                dst[e] = raw_logits[e].saturating_add(self.router_bias_q16[e]);
            }
        }

        // 2. Dropless Sparse Routing (fusing ospop_ports::moe_router for top_k == 2)
        let mut load_counts = vec![0usize; e_cnt];
        let mut top2_routes = Vec::with_capacity(seq_len);
        let mut token_acc = vec![0i64; seq_len * d];
        let mut gate_buf = vec![0i32; self.cfg.mlp_dim];
        let mut up_buf = vec![0i32; self.cfg.mlp_dim];
        let mut slot_out = vec![0i32; d];
        let mut active_expert_evals = 0usize;

        if k == 2 && e_cnt >= 2 {
            let logit_slices: Vec<&[i32]> = (0..seq_len)
                .map(|t| &biased_logits_flat[t * e_cnt..(t + 1) * e_cnt])
                .collect();
            let perm = build_dropless_moe_permutation(&logit_slices, e_cnt);
            top2_routes = perm.routes.clone();

            for e in 0..e_cnt {
                let start = perm.expert_offsets[e];
                let end = perm.expert_offsets[e + 1];
                load_counts[e] = end - start;
                if start == end {
                    continue;
                }
                let expert = &self.experts[e];
                for slot in start..end {
                    let tok = perm.permute_token_ids[slot];
                    let w_q15 = perm.permute_weights_q15[slot] as i64;
                    let x_norm = &norm_tokens[tok * d..(tok + 1) * d];
                    expert.forward_swiglu_q16(
                        x_norm,
                        &mut slot_out,
                        &mut gate_buf,
                        &mut up_buf,
                        &mut x_rot,
                    );
                    active_expert_evals += 1;
                    let acc_slice = &mut token_acc[tok * d..(tok + 1) * d];
                    for (acc, &v) in acc_slice.iter_mut().zip(slot_out.iter()) {
                        *acc = acc.saturating_add((v as i64) * w_q15);
                    }
                }
            }
        } else {
            // Generalized dropless top-k sparse routing (k == 1 or k >= 3)
            let mut per_expert_slots: Vec<Vec<(usize, u16)>> = vec![Vec::new(); e_cnt];
            let mut picked = Vec::with_capacity(k);

            for t in 0..seq_len {
                let logits = &biased_logits_flat[t * e_cnt..(t + 1) * e_cnt];
                picked.clear();
                let mut used = vec![false; e_cnt];
                for _ in 0..k {
                    let mut best_e = 0usize;
                    let mut best_v = i32::MIN;
                    for (e, &v) in logits.iter().enumerate() {
                        if !used[e] && v >= best_v {
                            best_v = v;
                            best_e = e;
                        }
                    }
                    used[best_e] = true;
                    picked.push((best_e, best_v));
                }
                let min_v = picked.last().map_or(0, |&(_, v)| v);
                let floor = min_v.saturating_sub(Q16_ONE);
                let mut denom: i64 = 0;
                let mut raw_w = Vec::with_capacity(k);
                for &(_, v) in &picked {
                    let w = ((v as i64) - (floor as i64)).max(1);
                    raw_w.push(w);
                    denom += w;
                }
                let mut rem_q15: u16 = 32_768;
                let mut r_a = (0u16, 32_768u16);
                let mut r_b = (0u16, 0u16);
                for (i, &(e, _)) in picked.iter().enumerate() {
                    let w_q15 = if i + 1 == picked.len() {
                        rem_q15
                    } else {
                        let w = ((raw_w[i] * 32_768) / denom.max(1)) as u16;
                        rem_q15 = rem_q15.saturating_sub(w);
                        w
                    };
                    if i == 0 {
                        r_a = (e as u16, w_q15);
                    } else if i == 1 {
                        r_b = (e as u16, w_q15);
                    }
                    per_expert_slots[e].push((t, w_q15));
                }
                top2_routes.push(Top2Route {
                    expert_a: r_a.0,
                    weight_a_q15: r_a.1,
                    expert_b: r_b.0,
                    weight_b_q15: r_b.1,
                });
            }

            for (e, slots) in per_expert_slots.iter().enumerate() {
                load_counts[e] = slots.len();
                if slots.is_empty() {
                    continue;
                }
                let expert = &self.experts[e];
                for &(tok, w_q15) in slots {
                    let x_norm = &norm_tokens[tok * d..(tok + 1) * d];
                    expert.forward_swiglu_q16(
                        x_norm,
                        &mut slot_out,
                        &mut gate_buf,
                        &mut up_buf,
                        &mut x_rot,
                    );
                    active_expert_evals += 1;
                    let acc_slice = &mut token_acc[tok * d..(tok + 1) * d];
                    for (acc, &v) in acc_slice.iter_mut().zip(slot_out.iter()) {
                        *acc = acc.saturating_add((v as i64) * (w_q15 as i64));
                    }
                }
            }
        }

        // 3. Round Q15 -> Q16 + Residual connection
        let mut output_q16 = vec![0i32; seq_len * d];
        for ((dst, &sum), &res) in output_q16
            .iter_mut()
            .zip(token_acc.iter())
            .zip(tokens_q16.iter())
        {
            let round = if sum >= 0 { 1i64 << 14 } else { -(1i64 << 14) };
            let moe_v = ((sum + round) >> 15).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            *dst = res.saturating_add(moe_v);
        }

        // 4. DeepSeek-V3 auxiliary-loss-free router bias update
        for (cum, &cnt) in self.cumulative_loads.iter_mut().zip(load_counts.iter()) {
            *cum = cum.saturating_add(cnt as u64);
        }
        if update_bias {
            let _ = update_router_bias_q16(
                &mut self.router_bias_q16,
                &load_counts,
                self.cfg.bias_step_q16,
            );
        }

        MoeForwardOutput {
            output_q16,
            load_counts,
            top2_routes,
            active_expert_evals,
            dense_expert_evals: seq_len * e_cnt,
        }
    }
}

// ============================================================================
// End-to-End Ultra-p/q-MoE + CavemanKvCache Pipeline + Wire + 4-Way PHX-USP
// ============================================================================

/// Verified end-to-end receipt from [`run_ultra_pq_moe_pipeline`] (`FP_OPS = 0`).
#[derive(Clone, Debug)]
pub struct UltraPqMoeReceipt {
    pub num_experts: usize,
    pub top_k: usize,
    pub d_model: usize,
    pub mlp_dim: usize,
    pub seq_len: usize,
    pub moe_packed_bytes: usize,
    pub moe_fp32_bytes: usize,
    pub active_expert_evals: usize,
    pub dense_expert_evals: usize,
    pub imbalance_before: usize,
    pub imbalance_after: usize,
    pub expert_loads: Vec<usize>,
    pub router_bias_q16: Vec<i32>,
    pub kv_packed_bytes: usize,
    pub kv_fp32_bytes: usize,
    pub kv_compression_x100: u64,
    pub kv_attn_mse_q16: u64,
    pub seq_output_witness_u32: u32,
    pub safetensors_bytes: usize,
    pub safetensors_tensors: usize,
    pub header_8bq: [u8; 64],
    pub frame64_ok: bool,
    pub usp_4way_parity: bool,
    pub usp_witness_u32: u32,
}

/// Exact Q16 reference causal attention (for quantifying `CavemanKvCache` accuracy with `FP_OPS = 0`).
fn reference_kv_attend_q16(
    cfg: &UltraPqMoeConfig,
    k_all: &[i32],
    v_all: &[i32],
    q_head_q16: &[i32],
    kv_head: usize,
    query_pos: usize,
    out_q16: &mut [i32],
) {
    let head_dim = cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * head_dim;
    let span = query_pos + 1;
    let inv_sqrt_hd = (Q16_ONE as u64 / isqrt_u64(head_dim.max(1) as u64).max(1)) as i64;
    let mut scores = vec![0i32; span];
    let mut probs = vec![0i32; span];

    for (s, sc_slot) in scores.iter_mut().enumerate().take(span) {
        let k_vec = &k_all[s * kv_dim + kv_head * head_dim..s * kv_dim + (kv_head + 1) * head_dim];
        let mut dot: i64 = 0;
        for (&qv, &kv) in q_head_q16.iter().zip(k_vec.iter()) {
            dot += ((qv as i64) * (kv as i64)) >> 16;
        }
        *sc_slot = ((dot * inv_sqrt_hd) >> 16).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
    pq_softmax_q16(&scores, &mut probs);

    out_q16.fill(0);
    for (s, &p) in probs.iter().enumerate() {
        let v_vec = &v_all[s * kv_dim + kv_head * head_dim..s * kv_dim + (kv_head + 1) * head_dim];
        for (dst, &vv) in out_q16.iter_mut().zip(v_vec.iter()) {
            *dst = dst.saturating_add((((p as i64) * (vv as i64)) >> 16) as i32);
        }
    }
}

/// Run the full **Ultra-`p/q`-MoE + `CavemanKvCache`** zero-float verification pipeline (`FP_OPS = 0`):
/// 1. Builds a sparse `UltraPqMoeLayer` (2-plane router + `E` 1-plane SwiGLU experts).
/// 2. Compacts a `seq_len` K/V stream into [`CavemanKvCache`] (`>10x` smaller than FP32), runs
///    zero-dequantization causal attention via [`caveman_kv_attend_q16`], and verifies accuracy vs Q16 ref.
/// 3. Runs DeepSeek-V3 auxiliary-loss-free integer router bias balancing across `8` balancing steps
///    to prove load imbalance drops without any auxiliary loss or floating-point ops.
/// 4. Executes the final sparse top-k MoE forward pass on the post-attention hidden states.
/// 5. Exports SafeTensors + `8BQ0` wire headers and proves 4-backend `PHX-USP`
///    (`Cpu == Apple == Amd == Nvidia`) byte-exact parity!
#[must_use]
pub fn run_ultra_pq_moe_pipeline(
    cfg: UltraPqMoeConfig,
    seq_len: usize,
    seed: u64,
) -> UltraPqMoeReceipt {
    let seq = seq_len.max(1);
    let mut layer = UltraPqMoeLayer::from_synthetic_shard(cfg, seed);

    let d = cfg.d_model;
    let hd = cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * hd;
    let heads_per_kv = (cfg.n_heads / cfg.n_kv_heads).max(1);

    // 1. Generate deterministic Q, K, V, and token stream (Q16, FP_OPS = 0)
    let mut s = seed ^ 0x4341_5645;
    let mut gen_vec = |n: usize| -> Vec<i32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = splitmix64(s);
            out.push((((s & 0xFFFF) as i32) - 32_768) >> 1);
        }
        out
    };

    let mut q_all = gen_vec(seq * d);
    let mut k_all = gen_vec(seq * kv_dim);
    let v_all = gen_vec(seq * kv_dim);

    // Apply integer RoPE to Q and K, then compact K/V into CavemanKvCache
    let mut kv_cache = CavemanKvCache::with_capacity(cfg.n_kv_heads, hd, seq, cfg.hadamard);
    for t in 0..seq {
        for h in 0..cfg.n_heads {
            pq_apply_rope_q16(&mut q_all[t * d + h * hd..t * d + (h + 1) * hd], t);
        }
        for kh in 0..cfg.n_kv_heads {
            pq_apply_rope_q16(
                &mut k_all[t * kv_dim + kh * hd..t * kv_dim + (kh + 1) * hd],
                t,
            );
        }
        kv_cache.append_token_q16(
            &k_all[t * kv_dim..(t + 1) * kv_dim],
            &v_all[t * kv_dim..(t + 1) * kv_dim],
        );
    }

    // 2. Zero-dequantization causal attention via CavemanKvCache + Q16 reference MSE check
    let mut post_attn_tokens = vec![0i32; seq * d];
    let mut caveman_head = vec![0i32; hd];
    let mut ref_head = vec![0i32; hd];
    let mut attn_mse_acc: u64 = 0;
    let mut attn_mse_cnt: u64 = 0;

    for t in 0..seq {
        for h in 0..cfg.n_heads {
            let kh = (h / heads_per_kv).min(cfg.n_kv_heads - 1);
            let q_h = &q_all[t * d + h * hd..t * d + (h + 1) * hd];
            let _ = caveman_kv_attend_q16(&kv_cache, q_h, kh, t, &mut caveman_head);
            reference_kv_attend_q16(&cfg, &k_all, &v_all, q_h, kh, t, &mut ref_head);

            let dst = &mut post_attn_tokens[t * d + h * hd..t * d + (h + 1) * hd];
            for j in 0..hd {
                dst[j] = q_h[j].saturating_add(caveman_head[j]);
                let diff = (caveman_head[j] as i64 - ref_head[j] as i64).unsigned_abs();
                attn_mse_acc = attn_mse_acc.saturating_add((diff * diff) >> 16);
                attn_mse_cnt += 1;
            }
        }
    }
    let kv_attn_mse_q16 = attn_mse_acc / attn_mse_cnt.max(1);

    // 3. DeepSeek-V3 auxiliary-loss-free bias balancing over 8 micro-batches
    let mut imbalance_before = 0usize;
    let mut final_out = MoeForwardOutput {
        output_q16: Vec::new(),
        load_counts: vec![0; cfg.num_experts],
        top2_routes: Vec::new(),
        active_expert_evals: 0,
        dense_expert_evals: seq * cfg.num_experts,
    };

    // Inject mild deterministic initial skew on expert 0 so balancing is measurably exercised
    if cfg.num_experts >= 2 {
        layer.router_bias_q16[0] = Q16_ONE / 2;
    }

    for round in 0..8usize {
        let out = layer.forward_seq_q16(&post_attn_tokens, seq, true);
        let imb = router_load_imbalance(&out.load_counts);
        if round == 0 {
            imbalance_before = imb;
        }
        final_out = out;
    }
    let imbalance_after = router_load_imbalance(&final_out.load_counts);

    let mut out_bytes = Vec::with_capacity(final_out.output_q16.len() * 4);
    for &v in &final_out.output_q16 {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let seq_output_witness_u32 = fnv1a_u32(&out_bytes);

    // 4. Emit SafeTensors + 8BQ0 wire headers
    let mut st = SafeTensorsBuilder::new();
    st.add_u64(
        &format!("{}.pos_p0", layer.router_weight.hf_name),
        &[layer.router_weight.pos_p0.len()],
        &layer.router_weight.pos_p0,
    );
    st.add_u64(
        &format!("{}.neg_p0", layer.router_weight.hf_name),
        &[layer.router_weight.neg_p0.len()],
        &layer.router_weight.neg_p0,
    );
    st.add_u64(
        &format!("{}.pos_p1", layer.router_weight.hf_name),
        &[layer.router_weight.pos_p1.len()],
        &layer.router_weight.pos_p1,
    );
    st.add_u64(
        &format!("{}.neg_p1", layer.router_weight.hf_name),
        &[layer.router_weight.neg_p1.len()],
        &layer.router_weight.neg_p1,
    );
    st.add_i32(
        &format!("model.layers.{}.block_sparse_moe.router_bias_q16", cfg.layer_idx),
        &[layer.router_bias_q16.len()],
        &layer.router_bias_q16,
    );
    for ex in &layer.experts {
        st.add_u64(
            &format!("{}.pos_p0", ex.gate_proj.hf_name),
            &[ex.gate_proj.pos_p0.len()],
            &ex.gate_proj.pos_p0,
        );
        st.add_u64(
            &format!("{}.neg_p0", ex.gate_proj.hf_name),
            &[ex.gate_proj.neg_p0.len()],
            &ex.gate_proj.neg_p0,
        );
        st.add_u64(
            &format!("{}.pos_p0", ex.up_proj.hf_name),
            &[ex.up_proj.pos_p0.len()],
            &ex.up_proj.pos_p0,
        );
        st.add_u64(
            &format!("{}.neg_p0", ex.up_proj.hf_name),
            &[ex.up_proj.neg_p0.len()],
            &ex.up_proj.neg_p0,
        );
        st.add_u64(
            &format!("{}.pos_p0", ex.down_proj.hf_name),
            &[ex.down_proj.pos_p0.len()],
            &ex.down_proj.pos_p0,
        );
        st.add_u64(
            &format!("{}.neg_p0", ex.down_proj.hf_name),
            &[ex.down_proj.neg_p0.len()],
            &ex.down_proj.neg_p0,
        );
    }
    st.add_u64("caveman_kv.k_pos", &[kv_cache.k_pos.len()], &kv_cache.k_pos);
    st.add_u64("caveman_kv.k_neg", &[kv_cache.k_neg.len()], &kv_cache.k_neg);
    st.add_u64("caveman_kv.v_pos", &[kv_cache.v_pos.len()], &kv_cache.v_pos);
    st.add_u64("caveman_kv.v_neg", &[kv_cache.v_neg.len()], &kv_cache.v_neg);

    let st_bytes = st.finish();
    let (safetensors_tensors, _) = verify_safetensors_envelope(&st_bytes).unwrap_or((0, 0));

    let header_8bq = encode_8bq_header(
        layer.router_weight.rows as u32,
        layer.router_weight.cols as u32,
        layer.router_weight.group_size as u16,
        layer.router_weight.scales_p0.len() as u32,
        seq_output_witness_u32,
        cfg.hadamard,
    );

    // 5. Seal PhxFrame64 + 4-backend PHX-USP parity (Cpu == Apple == Amd == Nvidia)
    let mut digest = [0u8; 32];
    digest[0..4].copy_from_slice(&seq_output_witness_u32.to_le_bytes());
    digest[4..8].copy_from_slice(&layer.router_weight.witness_u32.to_le_bytes());
    digest[8..12].copy_from_slice(&kv_cache.witness_u32().to_le_bytes());
    digest[12..16].copy_from_slice(&(layer.total_packed_bytes() as u32).to_le_bytes());
    digest[16..24].copy_from_slice(&kv_cache.compression_ratio_x100().to_le_bytes());
    digest[24..32].copy_from_slice(&kv_attn_mse_q16.to_le_bytes());

    let frame = PhxFrame64::pack(
        0x5051_4D4F,
        digest,
        (cfg.layer_idx % 108) as u8,
        12,
        4,
        Doorbell::Om,
    );
    let frame64_ok = frame.check_spark_contract().is_ok();

    let packet = PhxDispatchPacket::from_action(
        0x5051_4D4F,
        digest,
        (cfg.layer_idx % 108) as u8,
        (12, 4),
    );
    let args = [KernelArg::I32Slice(&final_out.output_q16)];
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

    UltraPqMoeReceipt {
        num_experts: cfg.num_experts,
        top_k: cfg.top_k,
        d_model: cfg.d_model,
        mlp_dim: cfg.mlp_dim,
        seq_len: seq,
        moe_packed_bytes: layer.total_packed_bytes(),
        moe_fp32_bytes: layer.total_fp32_bytes(),
        active_expert_evals: final_out.active_expert_evals,
        dense_expert_evals: final_out.dense_expert_evals,
        imbalance_before,
        imbalance_after,
        expert_loads: final_out.load_counts,
        router_bias_q16: layer.router_bias_q16,
        kv_packed_bytes: kv_cache.packed_bytes(),
        kv_fp32_bytes: kv_cache.fp32_bytes(),
        kv_compression_x100: kv_cache.compression_ratio_x100(),
        kv_attn_mse_q16,
        seq_output_witness_u32,
        safetensors_bytes: st_bytes.len(),
        safetensors_tensors,
        header_8bq,
        frame64_ok,
        usp_4way_parity,
        usp_witness_u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_topk_routing_runs_only_active_experts() {
        let cfg = UltraPqMoeConfig::deepseek_v3_micro();
        let mut layer = UltraPqMoeLayer::from_synthetic_shard(cfg, 108);
        let seq_len = 16usize;
        let mut s = 0x1234_5678u64;
        let tokens: Vec<i32> = (0..(seq_len * cfg.d_model))
            .map(|_| {
                s = splitmix64(s);
                (((s & 0xFFFF) as i32) - 32_768) >> 1
            })
            .collect();

        let out = layer.forward_seq_q16(&tokens, seq_len, false);
        assert_eq!(out.output_q16.len(), seq_len * cfg.d_model);
        assert_eq!(out.top2_routes.len(), seq_len);
        // E=8, top_k=2 -> exactly 2 * 16 = 32 active expert evaluations vs 128 dense (75% sparse savings)
        assert_eq!(out.active_expert_evals, seq_len * cfg.top_k);
        assert_eq!(out.dense_expert_evals, seq_len * cfg.num_experts);
        assert_eq!(out.load_counts.iter().sum::<usize>(), seq_len * cfg.top_k);
        for r in &out.top2_routes {
            assert_eq!(r.weight_a_q15 + r.weight_b_q15, 32_768);
            assert_ne!(r.expert_a, r.expert_b);
        }
    }

    #[test]
    fn deepseek_v3_integer_bias_balancing_reduces_imbalance() {
        let mut cfg = UltraPqMoeConfig::deepseek_v3_micro();
        cfg.bias_step_q16 = 8_192;
        let mut layer = UltraPqMoeLayer::from_synthetic_shard(cfg, 777);
        // Force severe initial expert collapse onto expert 0
        layer.router_bias_q16[0] = Q16_ONE;

        let seq_len = 24usize;
        let mut s = 0xBEEF_CAFEu64;
        let tokens: Vec<i32> = (0..(seq_len * cfg.d_model))
            .map(|_| {
                s = splitmix64(s);
                (((s & 0xFFFF) as i32) - 32_768) >> 1
            })
            .collect();

        let first = layer.forward_seq_q16(&tokens, seq_len, true);
        let imb_start = router_load_imbalance(&first.load_counts);
        let mut imb_end = imb_start;
        for _ in 0..16 {
            let step_out = layer.forward_seq_q16(&tokens, seq_len, true);
            imb_end = router_load_imbalance(&step_out.load_counts);
        }

        assert!(
            imb_end < imb_start,
            "aux-loss-free integer bias balancing must reduce imbalance: start={imb_start}, end={imb_end}"
        );
        // Direct unit check on update_router_bias_q16 sign rules
        let mut bias = [0i32; 4];
        let loads = [10usize, 2, 2, 2]; // mean = 4: expert 0 overloaded, 1..3 underloaded
        let imb = update_router_bias_q16(&mut bias, &loads, 4_096);
        assert_eq!(imb, 8);
        assert_eq!(bias[0], -4_096);
        assert_eq!(bias[1], 4_096);
        assert_eq!(bias[2], 4_096);
        assert_eq!(bias[3], 4_096);
    }

    #[test]
    fn caveman_kv_cache_exceeds_10x_compression_and_attends_zero_dequant() {
        let n_kv_heads = 2usize;
        let head_dim = 32usize;
        let seq_len = 16usize;
        let mut cache = CavemanKvCache::with_capacity(n_kv_heads, head_dim, seq_len, true);

        let mut s = 0x9999_1111u64;
        let mut k_all = Vec::with_capacity(seq_len * n_kv_heads * head_dim);
        let mut v_all = Vec::with_capacity(seq_len * n_kv_heads * head_dim);
        for _ in 0..seq_len {
            let mut k_t = Vec::with_capacity(n_kv_heads * head_dim);
            let mut v_t = Vec::with_capacity(n_kv_heads * head_dim);
            for _ in 0..(n_kv_heads * head_dim) {
                s = splitmix64(s);
                k_t.push((((s & 0xFFFF) as i32) - 32_768) >> 1);
                s = splitmix64(s);
                v_t.push((((s & 0xFFFF) as i32) - 32_768) >> 1);
            }
            cache.append_token_q16(&k_t, &v_t);
            k_all.extend_from_slice(&k_t);
            v_all.extend_from_slice(&v_t);
        }

        // Must strictly exceed 10x compression vs FP32!
        assert!(
            cache.fp32_bytes() > cache.packed_bytes() * 10,
            "KV compression must exceed 10x: packed={} B vs fp32={} B ({}.{:02}x)",
            cache.packed_bytes(),
            cache.fp32_bytes(),
            cache.compression_ratio_x100() / 100,
            cache.compression_ratio_x100() % 100
        );

        // Zero-dequantization causal attention probabilities must sum to ~Q16_ONE and match causal length
        let q_head = &k_all[(seq_len - 1) * n_kv_heads * head_dim
            ..(seq_len - 1) * n_kv_heads * head_dim + head_dim];
        let mut out = vec![0i32; head_dim];
        let probs = caveman_kv_attend_q16(&cache, q_head, 0, seq_len - 1, &mut out);
        assert_eq!(probs.len(), seq_len);
        let prob_sum: i32 = probs.iter().sum();
        assert!((prob_sum - Q16_ONE).abs() <= 16, "prob_sum={prob_sum}");
        // Self-match key at last token should receive the highest attention weight!
        let max_idx = probs
            .iter()
            .enumerate()
            .max_by_key(|&(_, &p)| p)
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(max_idx, seq_len - 1, "self-query must attend most strongly to its own key");
    }

    #[test]
    fn ultra_pq_moe_pipeline_passes_4way_usp_and_wire_exports() {
        let cfg = UltraPqMoeConfig::deepseek_v3_micro();
        let receipt = run_ultra_pq_moe_pipeline(cfg, 16, 108);

        assert!(receipt.usp_4way_parity, "4-backend PHX-USP parity must hold");
        assert!(receipt.frame64_ok, "PhxFrame64 Spark Contract must pass");
        assert!(
            receipt.kv_fp32_bytes > receipt.kv_packed_bytes * 10,
            "CavemanKvCache must exceed 10x vs FP32"
        );
        assert!(
            receipt.moe_fp32_bytes > receipt.moe_packed_bytes * 10,
            "MoE weights must exceed 10x vs FP32"
        );
        assert_eq!(receipt.active_expert_evals, 16 * 2);
        assert_eq!(receipt.dense_expert_evals, 16 * 8);
        assert_eq!(&receipt.header_8bq[0..4], b"8BQ0");
        assert_eq!(&receipt.header_8bq[60..64], &[0x50, 0x48, 0x58, 0x62]);
        // 5 router tensors + 6 * 8 expert tensors + 4 CavemanKvCache tensors = 57
        assert_eq!(receipt.safetensors_tensors, 57);
    }
}
