//! AllenAI #7 (`Longformer` sliding-window attention) + #8 (`Liger` fused-linear cross-entropy)
//! + NVIDIA #3/#4/#5 (`TensorRT-LLM`/`cuDNN`/`nvFuser` static fusion graph scheduler), `FP_OPS = 0`.

use alloc::vec::Vec;

const EXP_LUT_Q15: [u16; 32] = [
    32768, 25520, 19875, 15478, 12054, 9388, 7311, 5694, 4434, 3453, 2689, 2094, 1631, 1270, 989,
    770, 600, 467, 364, 283, 221, 172, 134, 104, 81, 63, 49, 38, 30, 23, 18, 14,
];

/// Zero-float `Longformer`-style local sliding-window attention (`O(N * W)` memory & time).
/// `q`, `k`, `v`, `out` have shape `[seq_len * head_dim]` in Q8 integers; `window_radius` bounds local attend.
pub fn sliding_window_attn_q15(
    q: &[i32],
    k: &[i32],
    v: &[i32],
    out: &mut [i32],
    seq_len: usize,
    head_dim: usize,
    window_radius: usize,
) {
    let mut scores = alloc::vec![0i32; 2 * window_radius + 1];
    let mut weights = alloc::vec![0u16; 2 * window_radius + 1];

    for t in 0..seq_len {
        let lo = t.saturating_sub(window_radius);
        let hi = (t + window_radius + 1).min(seq_len);
        let span = hi - lo;

        let mut max_s = i32::MIN;
        for (idx, s_pos) in (lo..hi).enumerate() {
            let mut dot: i64 = 0;
            for d in 0..head_dim {
                dot += (q[t * head_dim + d] as i64) * (k[s_pos * head_dim + d] as i64);
            }
            let sc = (dot >> 10) as i32;
            scores[idx] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }

        let mut sum_w: u32 = 0;
        for idx in 0..span {
            let diff = max_s.saturating_sub(scores[idx]).clamp(0, 31) as usize;
            let w = EXP_LUT_Q15[diff];
            weights[idx] = w;
            sum_w += w as u32;
        }
        let denom = sum_w.max(1);
        for w in weights.iter_mut().take(span) {
            *w = (((*w as u32) << 15) / denom) as u16;
        }

        for d in 0..head_dim {
            let mut acc: i64 = 0;
            for (idx, s_pos) in (lo..hi).enumerate() {
                acc += (weights[idx] as i64) * (v[s_pos * head_dim + d] as i64);
            }
            out[t * head_dim + d] = (acc >> 15) as i32;
        }
    }
}

/// Zero-float `Liger`-style chunked fused-linear cross-entropy (never materializes `[T, V]` logit matrix!).
/// Returns integer Q8 negative log-likelihood (`-log2(p_target)` scaled by 256, `FP_OPS = 0`).
#[must_use]
pub fn liger_fused_linear_xent_q8(
    hidden_q8: &[i32],      // [dim]
    lm_head_rows_q8: &[i8], // [vocab * dim]
    vocab: usize,
    dim: usize,
    target_id: usize,
) -> u32 {
    if vocab == 0 || dim == 0 || target_id >= vocab {
        return 0;
    }
    let mut max_logit = i32::MIN;
    let mut target_logit = 0i32;

    // Pass 1: streaming max + target logit (O(1) RAM)
    for v_idx in 0..vocab {
        let base = v_idx * dim;
        let mut dot: i64 = 0;
        for d in 0..dim {
            dot += (hidden_q8[d] as i64) * (lm_head_rows_q8[base + d] as i64);
        }
        let logit = (dot >> 10) as i32;
        if logit > max_logit {
            max_logit = logit;
        }
        if v_idx == target_id {
            target_logit = logit;
        }
    }

    // Pass 2: streaming LUT partition sum Z in Q15 (O(1) RAM)
    let mut z_q15: u64 = 0;
    for v_idx in 0..vocab {
        let base = v_idx * dim;
        let mut dot: i64 = 0;
        for d in 0..dim {
            dot += (hidden_q8[d] as i64) * (lm_head_rows_q8[base + d] as i64);
        }
        let logit = (dot >> 10) as i32;
        let diff = max_logit.saturating_sub(logit).clamp(0, 31) as usize;
        z_q15 += EXP_LUT_Q15[diff] as u64;
    }

    // Approximate log2(Z / 32768) via leading_zeros in Q8 + (max_logit - target_logit) * 64
    let z_scaled = z_q15.max(32_768);
    let log2_z_int = (63 - z_scaled.leading_zeros()).saturating_sub(15);
    let gap = max_logit.saturating_sub(target_logit) as u32;
    (log2_z_int << 8).saturating_add(gap.saturating_mul(64))
}

/// `nvFuser`-style static fusion graph operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphOp {
    RmsNorm,
    Rope,
    TernaryGemv,
    SwiGlu,
    LoraEpilogue,
    SlidingAttn,
    AllReduce,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedKernelLaunch {
    pub ops: Vec<GraphOp>,
}

/// Static `#![no_std]` fusion scheduler: merges `(RmsNorm+Rope)` and `(TernaryGemv+SwiGlu+LoraEpilogue)`.
#[must_use]
pub fn plan_fusion_schedule(ops: &[GraphOp]) -> Vec<FusedKernelLaunch> {
    let mut launches: Vec<FusedKernelLaunch> = Vec::new();
    let mut i = 0usize;
    while i < ops.len() {
        let mut group = Vec::new();
        group.push(ops[i]);
        while i + 1 < ops.len() {
            let can_fuse = matches!(
                (ops[i], ops[i + 1]),
                (GraphOp::RmsNorm, GraphOp::Rope)
                    | (GraphOp::TernaryGemv, GraphOp::SwiGlu)
                    | (GraphOp::TernaryGemv, GraphOp::LoraEpilogue)
                    | (GraphOp::SwiGlu, GraphOp::LoraEpilogue)
            );
            if can_fuse {
                i += 1;
                group.push(ops[i]);
            } else {
                break;
            }
        }
        launches.push(FusedKernelLaunch { ops: group });
        i += 1;
    }
    launches
}
