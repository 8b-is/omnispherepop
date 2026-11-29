//! AllenAI #5 (`rustberta-snli` 3-way entailment/neutral/contradiction) + #9 (`AllenNLP` integer LSTM cell).
//! Zero-float `#![no_std]` cognitive loop primitives for Phoenix resynthesis.

const SIGMOID_LUT_Q14: [i16; 17] = [
    5, 15, 40, 109, 295, 777, 1953, 4406, 8192, 11978, 14431, 15607, 16089, 16275, 16344, 16369,
    16379,
];

#[inline]
#[must_use]
pub fn sigmoid_q14(x_q8: i32) -> i32 {
    let clamped = x_q8.clamp(-2048, 2048);
    let shifted = (clamped + 2048) as usize;
    let idx = shifted >> 8;
    let frac = (shifted & 0xFF) as i32;
    if idx >= 16 {
        SIGMOID_LUT_Q14[16] as i32
    } else {
        let y0 = SIGMOID_LUT_Q14[idx] as i32;
        let y1 = SIGMOID_LUT_Q14[idx + 1] as i32;
        y0 + (((y1 - y0) * frac) >> 8)
    }
}

/// Exact integer `tanh(x) = 2 * sigmoid(2x) - 1` in Q14 (`-16384..=+16384`, `FP_OPS = 0`).
#[inline]
#[must_use]
pub fn tanh_q14(x_q8: i32) -> i32 {
    (sigmoid_q14(x_q8.saturating_mul(2)) << 1) - 16_384
}

/// Kleene 3-valued SNLI verdict (`rustberta-snli` head -> PHX balanced ternary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum SnliTrit {
    Contradiction = -1,
    Neutral = 0,
    Entailment = 1,
}

/// Classify a thought trace into `{Entailment (+1), Neutral (0), Contradiction (-1)}` in Q16 integer math.
#[must_use]
pub fn snli_ternary_score_q16(entail_q16: i32, neutral_q16: i32, contra_q16: i32) -> SnliTrit {
    if entail_q16 > neutral_q16 && entail_q16 > contra_q16 {
        SnliTrit::Entailment
    } else if contra_q16 > neutral_q16 && contra_q16 >= entail_q16 {
        SnliTrit::Contradiction
    } else {
        SnliTrit::Neutral
    }
}

/// Deterministic zero-float LSTM cell update in Q14 (`c_next`, `h_next`) from pre-activation gates `[i, f, g, o]` in Q8.
#[inline]
#[must_use]
pub fn lstm_cell_step_q14(c_prev_q14: i32, gates_ifgo_q8: [i32; 4]) -> (i32, i32) {
    let i_g = sigmoid_q14(gates_ifgo_q8[0]) as i64;
    let f_g = sigmoid_q14(gates_ifgo_q8[1]) as i64;
    let g_g = tanh_q14(gates_ifgo_q8[2]) as i64;
    let o_g = sigmoid_q14(gates_ifgo_q8[3]) as i64;

    let c_next = (((f_g * (c_prev_q14 as i64)) + (i_g * g_g)) >> 14) as i32;
    let h_next = ((o_g * (tanh_q14(c_next >> 6) as i64)) >> 14) as i32;
    (c_next, h_next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cute_layout::{split_disjoint_tiles_mut, CuteLayout};
    use crate::fused_ops::{
        liger_fused_linear_xent_q8, plan_fusion_schedule, sliding_window_attn_q15, GraphOp,
    };
    use crate::moe_router::{build_dropless_moe_permutation, unpermute_moe_outputs_i32};
    use crate::trace_curate::{DatamapRing, DolmaBloom};
    use crate::train_collectives::{
        classify_tensor_precision_tier, nccl_ring_allreduce_i64, skip_step_adamw_ternary_q16,
        PrecisionTier,
    };

    #[test]
    fn allenai_dolma_bloom_and_datamap_ring_dedup_and_filter() {
        let mut bloom = DolmaBloom::<16>::new();
        let mut f1 = [0u8; 64];
        f1[7] = 0x03;
        f1[63] = 0x62;
        assert!(!bloom.check_and_insert(&f1));
        assert!(bloom.check_and_insert(&f1));
        assert_eq!(bloom.unique_inserts(), 1);

        let mut ring = DatamapRing::<8, 16>::new();
        assert!(ring.ingest(f1, 40_000, 10_000));
        assert!(!ring.ingest(f1, 40_000, 10_000)); // duplicate rejected
        assert!(!ring.ingest(f1, 5_000, 10_000)); // low salience rejected
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.dropped_duplicates, 1);
        assert_eq!(ring.dropped_low_salience, 1);
    }

    #[test]
    fn olmo_megatron_dropless_moe_router_and_unpermute_exact() {
        let t0 = [100_000, 20_000, 80_000, 10_000];
        let t1 = [10_000, 90_000, 15_000, 70_000];
        let perm = build_dropless_moe_permutation(&[&t0, &t1], 4);
        assert_eq!(perm.routes[0].expert_a, 0);
        assert_eq!(perm.routes[0].expert_b, 2);
        assert_eq!(perm.routes[1].expert_a, 1);
        assert_eq!(perm.routes[1].expert_b, 3);
        assert_eq!(perm.permute_token_ids.len(), 4);

        let expert_outs = [1000i32; 4];
        let mut tok_out = [0i32; 2];
        unpermute_moe_outputs_i32(&perm, &expert_outs, &mut tok_out);
        assert_eq!(tok_out[0], 1000);
        assert_eq!(tok_out[1], 1000);
    }

    #[test]
    fn nvidia_cute_layout_swizzle_and_disjoint_tiles_work() {
        type L = CuteLayout<128, 64, 64, 1>;
        assert_eq!(L::coord_to_offset(3, 5), Some(3 * 64 + 5));
        assert_eq!(L::coord_to_offset(128, 0), None);
        assert_eq!(L::tile_count::<32, 16>(), (4, 4));
        let sw = L::swizzle_xor(0x120, 3, 4, 3);
        assert_eq!(L::swizzle_xor(sw, 3, 4, 3), 0x120); // involution

        let mut buf = [0u32; 16];
        for (i, tile) in split_disjoint_tiles_mut(&mut buf, 4).enumerate() {
            tile.fill(i as u32 + 1);
        }
        assert_eq!(buf[0], 1);
        assert_eq!(buf[15], 4);
    }

    #[test]
    fn longformer_liger_nvfuser_skipstep_nccl_snli_lstm_all_zero_float() {
        // Longformer sliding window
        let q = [256i32; 16];
        let k = [256i32; 16];
        let v = [100i32; 16];
        let mut out = [0i32; 16];
        sliding_window_attn_q15(&q, &k, &v, &mut out, 4, 4, 1);
        assert!(out.iter().all(|&x| (98..=101).contains(&x)));

        // Liger fused-linear cross-entropy
        let h = [256i32; 4];
        let head = [10i8, 10, 10, 10, -10, -10, -10, -10];
        let loss_good = liger_fused_linear_xent_q8(&h, &head, 2, 4, 0);
        let loss_bad = liger_fused_linear_xent_q8(&h, &head, 2, 4, 1);
        assert!(loss_good < loss_bad);

        // nvFuser static fusion schedule reduces 5 ops -> 2 fused launches!
        let sched = plan_fusion_schedule(&[
            GraphOp::RmsNorm,
            GraphOp::Rope,
            GraphOp::TernaryGemv,
            GraphOp::SwiGlu,
            GraphOp::LoraEpilogue,
        ]);
        assert_eq!(sched.len(), 2);

        // Model-Optimizer tiers + SkipStepAdamW + NCCL ring all-reduce
        assert_eq!(
            classify_tensor_precision_tier("embed_tokens.weight", 0, 32),
            PrecisionTier::Int8Unquantized
        );
        assert_eq!(
            classify_tensor_precision_tier("layers.10.mlp.down_proj", 10, 32),
            PrecisionTier::Group128OnePlane160Bpw
        );
        let mut w = [65_536i32; 4];
        let g_ok = [2_000i32; 4];
        let g_spike = [500_000i32; 4];
        let mut m = [0i32; 4];
        let mut v_s = [0u64; 4];
        let mut trits = [0i8; 4];
        assert!(!skip_step_adamw_ternary_q16(&mut w, &g_spike, &mut m, &mut v_s, &mut trits, 4096, 64, 10_000));
        assert!(skip_step_adamw_ternary_q16(&mut w, &g_ok, &mut m, &mut v_s, &mut trits, 4096, 64, 1_000_000));
        assert_eq!(trits[0], -1);

        let mut r0 = [10i64, -5];
        let mut r1 = [20i64, 15];
        let mut r2 = [32i64, 52];
        nccl_ring_allreduce_i64(&mut [&mut r0, &mut r1, &mut r2]);
        assert_eq!(r0, [62, 62]);
        assert_eq!(r2, [62, 62]);

        // SNLI + LSTM cognitive loop
        assert_eq!(snli_ternary_score_q16(50_000, 10_000, 5_000), SnliTrit::Entailment);
        assert_eq!(snli_ternary_score_q16(5_000, 10_000, 50_000), SnliTrit::Contradiction);
        let (c1, h1) = lstm_cell_step_q14(8_192, [512, 512, 512, 512]);
        assert!(c1 > 0 && h1 > 0);
    }
}
