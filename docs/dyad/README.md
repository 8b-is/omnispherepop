### Verification Receipt: `peterlodri-sec/omnispherepop` (`OmnispherepopRCOAnyRate`)

- Status: **PASS** (7/7 checks passed)
- Verified UTC: `2026-11-28T18:00:00Z`

| Check | Category | Observed | Gate | Result | Detail |
|---|---|---|---|---|---|
| `ospop_mtk_trajectory` | `completeness` | `0.0` | `== 0.0` | **PASS** | Tsit5 trajectories across forward (2.97 bpw) and sub-critical (2.40 bpw) regimes |
| `anyrate_3plane_mse_monotone` | `monotonicity` | `0.0` | `<= 0.0` | **PASS** | Empirical 3-plane Any-Rate MSE drops 10.77x (0.3496 -> 0.0842 -> 0.03246) |
| `ode_kl_sq_hadamard_decay` | `monotonicity` | `0.0` | `<= 1.0e-12` | **PASS** | SmoothQuant(alpha=0.5)+Hadamard relaxation converges toward 2.944 KL floor |
| `rco_forward_vs_below_threshold_ode` | `causal_control` | `0.369354` | `>= 0.25` | **PASS** | 2.97 bpw forward RCO diverges sharply from 2.40 bpw collapse |
| `rco_empirical_280bpw_control` | `causal_control` | `0.375` | `>= 0.35` | **PASS** | Measured Qwen3-1.7B RCO k=21/28 (37.5% fwd) vs reverse-order control (0.0%) |
| `dual_skill_jnsp_orthogonality` | `orthogonality` | `1.0e-5` | `< 0.001` | **PASS** | 28-layer Qwen3-1.7B global cos(Math_1.58b, MARL_1.58b) = -0.00001 |
| `anyrate_mse_q16_vs_tsit5` | `q16_parity` | `0.00895758` | `<= 0.05` | **PASS** | Fixed-point Q16.16 Euler matches continuous Tsit5 MSE relaxation within 0.05 |


<p align="center">
  <img src="omnispherepop_rco_graph.svg" alt="Omnispherepop RCO + Any-Rate Dyad Causal Graph" width="860">
</p>
