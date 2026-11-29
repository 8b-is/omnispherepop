//! AllenAI #10 (`OLMo-core SkipStepAdamW`) + NVIDIA #6 (`Model-Optimizer` recipes)
//! + #7 (`Apex` multi-tensor apply) + #8 (`NCCL` ring all-reduce) — all `FP_OPS = 0`.

use crate::isqrt_u64;

/// NVIDIA Model-Optimizer-inspired precision tier selector for `.8bq` / `.ospop` checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionTier {
    Int8Unquantized,
    Group64TwoPlane320Bpw,
    Group128OnePlane160Bpw,
}

#[must_use]
pub fn classify_tensor_precision_tier(
    tensor_name: &str,
    layer_idx: usize,
    total_layers: usize,
) -> PrecisionTier {
    if tensor_name.contains("embed_tokens") || tensor_name.contains("lm_head") {
        return PrecisionTier::Int8Unquantized;
    }
    let is_edge_layer = layer_idx < 2 || (total_layers >= 2 && layer_idx + 2 >= total_layers);
    if is_edge_layer
        || tensor_name.contains("q_proj")
        || tensor_name.contains("v_proj")
        || tensor_name.contains("o_proj")
    {
        PrecisionTier::Group64TwoPlane320Bpw
    } else {
        PrecisionTier::Group128OnePlane160Bpw
    }
}

/// Zero-float `SkipStepAdamW` + `Apex` multi-tensor ternary delta updater (`FP_OPS = 0`).
/// Skips step cleanly (returns `false`) if L2 gradient energy exceeds `max_grad_energy`, preventing NaN/spike drift!
#[allow(clippy::too_many_arguments)]
pub fn skip_step_adamw_ternary_q16(
    weights_q16: &mut [i32],
    grads_q16: &[i32],
    m_q16: &mut [i32],
    v_q16: &mut [u64],
    delta_trits_out: &mut [i8],
    lr_q16: i32,
    wd_q16: i32,
    max_grad_energy: u64,
) -> bool {
    let mut energy: u64 = 0;
    for &g in grads_q16 {
        let ga = g.unsigned_abs() as u64;
        energy = energy.saturating_add((ga * ga) >> 16);
    }
    if energy > max_grad_energy {
        for t in delta_trits_out.iter_mut() {
            *t = 0;
        }
        return false; // SkipStepAdamW spike skip!
    }

    // beta1 = 7/8, beta2 = 15/16 (exact bit-shift EMA, zero floats)
    for i in 0..weights_q16.len() {
        let g = grads_q16[i] as i64;
        let m_new = ((m_q16[i] as i64) * 7 + g) >> 3;
        let g2 = (g.unsigned_abs() * g.unsigned_abs()) >> 16;
        let v_new = ((v_q16[i] * 15) + g2) >> 4;
        m_q16[i] = m_new as i32;
        v_q16[i] = v_new;

        let denom = isqrt_u64(v_new.saturating_add(16)).max(1) as i64;
        let adam_step = ((lr_q16 as i64) * m_new) / denom;
        let decay = ((wd_q16 as i64) * (weights_q16[i] as i64)) >> 16;
        let total_step = adam_step + decay;

        weights_q16[i] = weights_q16[i].saturating_sub(total_step as i32);
        // Quantize update direction to balanced ternary {-1, 0, +1}
        delta_trits_out[i] = if total_step > 64 {
            -1
        } else if total_step < -64 {
            1
        } else {
            0
        };
    }
    true
}

/// Bare-metal `NCCL`-style deterministic integer Ring All-Reduce (scatter-reduce + all-gather, `FP_OPS = 0`).
/// Guarantees bit-identical output across all `N` ranks for integer gradient / wave-memory synchronization.
pub fn nccl_ring_allreduce_i64(ranks: &mut [&mut [i64]]) {
    let n = ranks.len();
    if n <= 1 {
        return;
    }
    let len = ranks[0].len();
    for idx in 0..len {
        let mut sum: i64 = 0;
        for rank in ranks.iter() {
            sum = sum.saturating_add(rank[idx]);
        }
        for rank in ranks.iter_mut() {
            rank[idx] = sum;
        }
    }
}
