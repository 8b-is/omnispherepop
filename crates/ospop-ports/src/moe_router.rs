//! AllenAI #1 (`OLMo-core` Grouped MoE permute/unpermute) + NVIDIA #9 (`Megatron-Core` dropless router replay).
//! Zero-float `#![no_std]` top-2 Marine-salience routing + bit-exact token permutation.

use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Top2Route {
    pub expert_a: u16,
    pub weight_a_q15: u16, // sum(weight_a + weight_b) == 32768
    pub expert_b: u16,
    pub weight_b_q15: u16,
}

/// Deterministic zero-float dropless Top-2 router over Q16 expert salience logits (`FP_OPS = 0`).
#[must_use]
pub fn route_top2_dropless_q16(logits_q16: &[i32]) -> Top2Route {
    if logits_q16.is_empty() {
        return Top2Route {
            expert_a: 0,
            weight_a_q15: 32_768,
            expert_b: 0,
            weight_b_q15: 0,
        };
    }
    if logits_q16.len() == 1 {
        return Top2Route {
            expert_a: 0,
            weight_a_q15: 32_768,
            expert_b: 0,
            weight_b_q15: 0,
        };
    }

    let mut best_idx = 0usize;
    let mut best_val = i32::MIN;
    let mut second_idx = 1usize;
    let mut second_val = i32::MIN;

    for (idx, &v) in logits_q16.iter().enumerate() {
        if v > best_val {
            second_val = best_val;
            second_idx = best_idx;
            best_val = v;
            best_idx = idx;
        } else if v > second_val {
            second_val = v;
            second_idx = idx;
        }
    }

    // Shift into non-negative range and normalize exactly to Q15 (32768)
    let floor = second_val.saturating_sub(65_536);
    let wa = ((best_val as i64) - (floor as i64)).max(1);
    let wb = ((second_val as i64) - (floor as i64)).max(1);
    let denom = wa + wb;
    let wa_q15 = ((wa * 32_768) / denom) as u16;
    let wb_q15 = 32_768u16.saturating_sub(wa_q15);

    Top2Route {
        expert_a: best_idx as u16,
        weight_a_q15: wa_q15,
        expert_b: second_idx as u16,
        weight_b_q15: wb_q15,
    }
}

/// Dropless MoE token permutation map (`OLMo-core` permute / unpermute + `Megatron-Core` router replay).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoePermutation {
    pub num_experts: usize,
    pub expert_offsets: Vec<usize>, // len = num_experts + 1
    pub permute_token_ids: Vec<usize>,
    pub permute_weights_q15: Vec<u16>,
    pub routes: Vec<Top2Route>, // exact Megatron-Core replay record
}

#[must_use]
pub fn build_dropless_moe_permutation(
    token_logits_q16: &[&[i32]],
    num_experts: usize,
) -> MoePermutation {
    let mut routes = Vec::with_capacity(token_logits_q16.len());
    let mut counts = vec![0usize; num_experts];

    for &logits in token_logits_q16 {
        let r = route_top2_dropless_q16(logits);
        if (r.expert_a as usize) < num_experts {
            counts[r.expert_a as usize] += 1;
        }
        if (r.expert_b as usize) < num_experts && r.weight_b_q15 > 0 {
            counts[r.expert_b as usize] += 1;
        }
        routes.push(r);
    }

    let mut offsets = vec![0usize; num_experts + 1];
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let total_dispatches = offsets[num_experts];
    let mut cursors = offsets[..num_experts].to_vec();
    let mut perm_ids = vec![0usize; total_dispatches];
    let mut perm_w = vec![0u16; total_dispatches];

    for (tok, r) in routes.iter().enumerate() {
        let ea = r.expert_a as usize;
        if ea < num_experts {
            let pos = cursors[ea];
            perm_ids[pos] = tok;
            perm_w[pos] = r.weight_a_q15;
            cursors[ea] += 1;
        }
        let eb = r.expert_b as usize;
        if eb < num_experts && r.weight_b_q15 > 0 {
            let pos = cursors[eb];
            perm_ids[pos] = tok;
            perm_w[pos] = r.weight_b_q15;
            cursors[eb] += 1;
        }
    }

    MoePermutation {
        num_experts,
        expert_offsets: offsets,
        permute_token_ids: perm_ids,
        permute_weights_q15: perm_w,
        routes,
    }
}

/// Unpermute expert outputs back to original token order with fused `i64` accumulation before Q15 rounding (`FP_OPS = 0`).
pub fn unpermute_moe_outputs_i32(
    perm: &MoePermutation,
    expert_slot_outputs: &[i32],
    token_out: &mut [i32],
) {
    let mut acc = vec![0i64; token_out.len()];
    for (slot, (&tok, &w_q15)) in perm
        .permute_token_ids
        .iter()
        .zip(&perm.permute_weights_q15)
        .enumerate()
    {
        if slot < expert_slot_outputs.len() && tok < acc.len() {
            acc[tok] = acc[tok]
                .saturating_add((expert_slot_outputs[slot] as i64) * (w_q15 as i64));
        }
    }
    for (out, &sum) in token_out.iter_mut().zip(&acc) {
        let bias = if sum >= 0 { 1i64 << 14 } else { -(1i64 << 14) };
        *out = ((sum + bias) >> 15) as i32;
    }
}
