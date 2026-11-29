//! Zero-float Graph-Native Thompson Sampling (GNTS) in pure integer Q16 (`FP_OPS = 0`, `#![no_std]`).
//! Uses deterministic `xorshift64` Irwin-Hall `N(0,1)` sampling (ZERO `libm`, ZERO floats)
//! and `TwoHeats`-modulated `graph_prior_q16` exploration/damping.

use alloc::vec::Vec;

use crate::{ActionTag, NodeId, RewardQ16, RewardWeightsQ16, UltraGraph, FEAT_DIM, Q16_ONE};

#[inline]
const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros() + 1) >> 1);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ArmStatsQ16 {
    pub mean: RewardQ16,
    pub pulls: u32,
    pub beta_q16: [i32; FEAT_DIM],
}

impl Default for ArmStatsQ16 {
    fn default() -> Self {
        Self {
            mean: RewardQ16::default(),
            pulls: 0,
            beta_q16: [0; FEAT_DIM],
        }
    }
}

/// Zero-float Graph-Native Thompson Sampler (`WstPolicy`).
pub struct WstPolicy {
    pub arms: Vec<(ActionTag, ArmStatsQ16)>,
    rng: u64,
    pub weights: RewardWeightsQ16,
    pub graph_prior_q16: i32,
    pub tummo_u4: u8,
    pub water_u4: u8,
    pub total_pulls: u64,
}

impl WstPolicy {
    #[must_use]
    pub fn new(seed: u64, arms: Vec<ActionTag>, weights: RewardWeightsQ16) -> Self {
        let s = if seed == 0 { 0x6201_0862_CAFE_F00D } else { seed };
        let arm_vec = arms.into_iter().map(|a| (a, ArmStatsQ16::default())).collect();
        Self {
            arms: arm_vec,
            rng: s,
            weights,
            graph_prior_q16: 16_384, // 0.25 in Q16
            tummo_u4: 8,
            water_u4: 8,
            total_pulls: 0,
        }
    }

    /// Update `TwoHeats` thermal state: high `tummo_u4` increases exploration noise; high `water_u4` dampens it.
    pub fn set_two_heats(&mut self, tummo_u4: u8, water_u4: u8) {
        self.tummo_u4 = tummo_u4 & 0x0F;
        self.water_u4 = water_u4 & 0x0F;
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    /// Exact zero-float Irwin-Hall `N(0, 1)` sample in Q16: sum of 12 uniform `[0, 65536)` minus `6 * 65536`.
    #[inline]
    fn sample_gauss_q16(&mut self) -> i32 {
        let mut sum: i64 = 0;
        let mut i = 0;
        while i < 12 {
            sum += (self.next_u64() & 0xFFFF) as i64;
            i += 1;
        }
        (sum - 6 * (Q16_ONE as i64)) as i32
    }

    /// Choose next `ActionTag` via Graph-Native Thompson Sampling (`O(|arms| * 16)`, `FP_OPS = 0`).
    pub fn choose(&mut self, graph: &UltraGraph, node: NodeId) -> ActionTag {
        let ctx = graph.embed_q16(node, 2);
        // Thermal exploration multiplier in Q8: (1 + tummo) / (1 + water) scaled to Q8
        let heat_scale_q8 = (((self.tummo_u4 as i64) + 1) << 8) / ((self.water_u4 as i64) + 1);
        let prior_w = self.graph_prior_q16 as i64;

        let mut best_action = ActionTag::NoOp;
        let mut best_score = i64::MIN;

        let n_arms = self.arms.len();
        let mut idx = 0;
        while idx < n_arms {
            let (tag, stats) = self.arms[idx];
            let mean_q16 = stats.mean.scalar_q16(self.weights) as i64;
            let prior_q16 = (dot_q16(&stats.beta_q16, &ctx) * prior_w) >> 16;

            // Posterior std ~ Q16_ONE / sqrt(1 + pulls), scaled by TwoHeats exploration factor
            let denom = isqrt_u64(((stats.pulls as u64) + 1) << 16).max(1) as i64; // sqrt(1+pulls) in Q8
            let u_q16 = self.sample_gauss_q16() as i64;
            let noise_q16 = (((u_q16 * heat_scale_q8) >> 8) * 16_384) / denom; // base std = 0.25

            let sample = mean_q16 + prior_q16 + noise_q16;
            if sample > best_score {
                best_score = sample;
                best_action = tag;
            }
            idx += 1;
        }
        best_action
    }

    /// Conjugate Q16 posterior + graph-neighborhood linear `β` update (`FP_OPS = 0`).
    pub fn update(&mut self, graph: &UltraGraph, node: NodeId, action: ActionTag, reward: RewardQ16) {
        let ctx = graph.embed_q16(node, 2);
        self.total_pulls += 1;
        if let Some((_, stats)) = self.arms.iter_mut().find(|(a, _)| *a == action) {
            stats.pulls = stats.pulls.saturating_add(1);
            // lr_q16 = Q16_ONE / sqrt(pulls) -> exact integer isqrt
            let sqrt_p_q8 = isqrt_u64((stats.pulls as u64) << 16).max(1) as i64;
            let lr_q16 = ((Q16_ONE as i64) << 8) / sqrt_p_q8;

            stats.mean.fidelity_q16 +=
                ((lr_q16 * ((reward.fidelity_q16 - stats.mean.fidelity_q16) as i64)) >> 16) as i32;
            stats.mean.compression_q16 +=
                ((lr_q16 * ((reward.compression_q16 - stats.mean.compression_q16) as i64)) >> 16)
                    as i32;
            stats.mean.replay_q16 +=
                ((lr_q16 * ((reward.replay_q16 - stats.mean.replay_q16) as i64)) >> 16) as i32;
            stats.mean.stability_q16 +=
                ((lr_q16 * ((reward.stability_q16 - stats.mean.stability_q16) as i64)) >> 16)
                    as i32;

            let r_q16 = reward.scalar_q16(self.weights) as i64;
            let pred_q16 = dot_q16(&stats.beta_q16, &ctx);
            let err_q16 = r_q16 - pred_q16;
            let mut i = 0;
            while i < FEAT_DIM {
                let grad = (err_q16 * (ctx[i] as i64)) >> 16;
                let step = (lr_q16 * grad) >> 18; // damped linear prior step
                stats.beta_q16[i] = stats.beta_q16[i]
                    .saturating_add(step as i32)
                    .clamp(-Q16_ONE, Q16_ONE);
                i += 1;
            }
        }
    }
}

#[inline]
fn dot_q16(a: &[i32; FEAT_DIM], b: &[i32; FEAT_DIM]) -> i64 {
    let mut s: i64 = 0;
    let mut i = 0;
    while i < FEAT_DIM {
        s += ((a[i] as i64) * (b[i] as i64)) >> 16;
        i += 1;
    }
    s
}
