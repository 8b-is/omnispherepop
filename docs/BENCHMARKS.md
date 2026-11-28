# Empirical Benchmarks (`Qwen/Qwen2.5-1.5B-Instruct`, Colab Tesla T4)

All numbers below were measured on real weights (`Qwen/Qwen2.5-1.5B-Instruct`, 28 layers, 196 linear projections, 1.31B linear weights, FP16) using free-tier Google Colab Tesla T4 GPUs (15.64 GB VRAM, PyTorch 2.14.1+cu130) on 2026-11-27, with bit-exact parity (`0.00e+00` sparsity and MSE diff) verified directly against the Rust `ospop` CLI binary.

Task: 48 deterministic held-out Countdown arithmetic reasoning problems (`seed=1337`: 24 × 3-number, 24 × 4-number), evaluated greedily with exact `fractions.Fraction` AST verification.

---

## 1. Walsh-Hadamard Pre-Rotation (`--hadamard`) vs Plain PTQ

Comparing plain `ospop` ternary (`Δ = 0.7·mean|w|`, `G=128`), 1-sided input-channel Walsh-Hadamard (`W' = W H_128`, matching `ospop quantize --hadamard`), and 2-sided Walsh-Hadamard (`H_128 W H_128`) across all 28 layers:

| Mode | Mean Layer KL | Worst Layer KL | Sparsity | Mean RMSE | `k=4/28` KL | `k=8/28` KL | `k=12/28` KL | `k=28/28` KL | `qdelta` A6P-L4 KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain` | 1.275 | 4.09 (`L13`) | 43.3% | 0.01290 | 0.82 | 2.59 | 6.68 | 11.76 | 10.29 |
| **`had1` (`W H`, CLI `--hadamard`)** | 1.092 | 4.00 (`L1`) | 42.2% | **0.01238** | 0.18 | **0.20** *(13× lower)* | **1.24** *(5.4× lower)* | 10.39 | 10.49 |
| **`had2` (`H W H`)** | **0.917** | **3.72 (`L12`)** | 42.2% | 0.01239 | **0.16** | 1.81 | 1.54 | **6.98** *(−40.6%)* | **9.90** |

**Key zero-shot PTQ observations:**
- Linear weight footprint shrinks from **2,620.4 MB (FP16) → 303.0 MB (5-trit packed, −88.4% vs FP16 / −95.0% vs FP32)**.
- At `k=8/28` (28.6% of layers at 1.6 bpw), zero-shot `had1` preserved **`83.3%` XML format compliance** (`KL=0.20`) whereas `plain` collapsed to `0.0%` format (`KL=2.59`).
- For `qdelta` (ultra-graph A6P Q16.16), sweeping levels `3..6` across all 28 layers gave a sharp U-shaped optimum at **Level 4 (`δ = 0.015625`)**: `46.7%` sparsity, `0.01326` RMSE, `KL=10.29` (vs L3 `14.30`, L5 `13.28`, L6 `13.54`).
- Full 28/28 zero-shot 1.6-bpw PTQ still collapses to `0.0%` exact accuracy without recovery, but **45 steps (32.3s on T4) of `r=16` LoRA recovery** on frozen 100% 1.6-bpw `ospop` weights dropped CE loss `11.262 → 0.761` and restored **`100.0%` XML format compliance**.

---

## 2. Pure Binary Dr. GRPO + 1.58-Bit `ospop` Ternary RLVR Diff Patching

Training LoRA (`r=16`, 18.46M params) with 80 steps of unbiased **Dr. GRPO** (`G=6`, pure binary exact-match reward `+1.0` + `+0.05` format gate, trained on 3-number Countdown only) and evaluating both dense FP16 updates and **1.58-bit `ospop`-quantized weight diffs (`W_base + ospop(ΔW)`)**:

| Configuration (48 held-out Countdown tasks) | ALL Acc | 3-Num | 4-Num (0-shot transfer) | XML Format | Mean Tokens |
|---|---:|---:|---:|---:|---:|
| `FP16 Base` | 12.5% | 25.0% | 0.0% | 52.1% | 108 |
| `FP16 Pure-Binary Dr. GRPO` (80 steps) | 20.8% | 29.2% | 12.5% | 97.9% | 117 |
| **`FP16 Base + ospop 1.58b Plain GRPO Diff`** *(−88.4% vs FP16)* | **25.0%** | **37.5%** | **12.5%** | **100.0%** | 106 |
| **`FP16 Base + ospop+had2 1.58b GRPO Diff`** | **22.9%** | **33.3%** | **12.5%** | **100.0%** | 102 |
| `Post-Hoc ospop+had2 of FP16 GRPO` (`4/28` ternary) | 16.7% | 25.0% | 8.3% | 93.8% | 122 |
| `Cold-Start STE Ternary-Aware Dr. GRPO` (`4/28 had1`, 35 steps) | 0.0% *(train 10.0%)* | 0.0% | 0.0% | 0.0% | 59 |

**Headline takeaways:**
1. **1.58-bit `ospop` ternary RLVR diffs outperform dense FP16 GRPO (`25.0%` & `22.9%` vs `20.8%`, 2× Base, `100%` format):** thresholding `ΔW` at `Δ = 0.7·mean|w|` denoises low-magnitude policy-gradient noise while compressing the diff from `2,620.4 MB → 303.0 MB` (5-trit packed).
2. **FP16 RLVR → post-hoc Hadamard hybrid (`16.7%`) beats cold-start STE (`0.0%` greedy):** cold-start STE flipped `0.050%–0.053%` of trits across all 4 STE layers (rolling train accuracy climbed `3.3% → 10.0%`) but drifted greedy format stability without an FP16 warm-start.

---

## 3. RLVR Trit-Flip Anatomy (`ospop trit-diff`)

Comparing pre- vs post-GRPO weights across all 196 adapted linear matrices (Run 1, 28 steps):
- **Global trit-flip rate:** `0.115%` of trits changed state, with **`0.00000%` direct `+1 ↔ -1` sign flips** (every transition crossed `0 ↔ ±1`).
- **Attention dominates RLVR plasticity (2.7× over `down_proj`):** `k_proj` `0.162%` > `q_proj` `0.160%` ≈ `o_proj` `0.160%` > `v_proj` `0.136%` > `up_proj` `0.133%` ≈ `gate_proj` `0.133%` ≫ `down_proj` `0.060%`.
- **Mid-network hub overlap:** Layers `12`, `13`, `14` are simultaneously the top ternary-sensitive layers (`KL = 3.08, 4.09, 3.46`) and the top RLVR trit-flip hub (`0.121%, 0.121%, 0.126%`).

### Direct Rust `ospop` CLI Verification

Verified on exported real 256×256 (`65,536` F32 values, `512` groups of `128`) Qwen2.5-1.5B checkpoints:

- **Run 1 Layer-14 GRPO (`o_proj`):**
  - `ospop --file ospop_grpo_layer14.safetensors quantize --tensor layer14.o_proj.base --group-size 128 --hadamard`: `13,108 B` (5-trit) vs `262,144 B` (F32, 95.0% smaller), sparsity `42.1%`, `hadamard_orthogonal_ok: true`.
  - `ospop --file ospop_grpo_layer14.safetensors trit-diff --base layer14.o_proj.base --target layer14.o_proj.grpo --group-size 128`: `144 / 65,536` changed (`0.220%` flip, `0` sign flips), 1.58b `delta_mse = 8.439e-10`. With `--hadamard`: `124 / 65,536` changed (`0.189%` flip, `0` sign flips).
- **Run 2 Layer-8 STE (`o_proj`):**
  - `ospop --file ospop_ste_verify.safetensors trit-diff --base layer8.o_proj.base --target layer8.o_proj.ste_post --group-size 128 --hadamard`: `33 / 65,536` changed (`0.050%` flip, `0` direct sign flips), `delta_sparsity = 38.5%`, `delta_packed5_bytes = 13,108 B`.

---

## 4. SmoothQuant + Walsh-Hadamard Fusion (`SQ(α) + had1`)

Applying per-channel SmoothQuant activation migration (`s_j = max|X_j|^α / max|W_j|^{1-α}`) before 1-sided Walsh-Hadamard rotation (`W' = (W · diag(s)) H_128`) across all 28 layers (`k = 28/28`, zero-shot 1.6-bpw PTQ):

| Fusion Mode | `α` | Full `28/28` KL | Mean Sparsity | Notes |
|---|---:|---:|---:|---|
| `plain` | 0.0 | 11.757 | 43.3% | Baseline zero-shot `ospop` |
| `plain + SQ` | 0.5 | 13.856 | 44.4% | SQ alone worsens plain ternary |
| `had1` | 0.0 | 10.394 | 42.2% | 1D Hadamard alone |
| `had2` | 0.0 | 6.982 | 42.2% | 2D Hadamard alone |
| `SQ + had1` | 0.3 | 6.673 | 42.2% | Beats `had2` with 1-sided transform |
| **`SQ + had1`** | **0.5** | **2.944** | **42.1%** | **4.0× lower full-model KL than plain** |
| `SQ + had1` | 0.7 | 11.198 | 42.0% | Over-migrates weight variance |

SmoothQuant (`α=0.5`) only unlocks its 4.0× KL reduction when paired with 1-sided input-channel Hadamard rotation (`had1`): smoothing balances channel scales while `H_128` spreads remaining spikes across the 128-wide quantization group (`k=4/28` global KL drops to `0.142`).

---

## 5. `s³` Cooperative MARL × Omnispherepop 1.58-Bit Swarm Diff (`HuggingFaceSwarms/s3-maze`)

Inspired by *s³: Scaling Small Swarms* (`arXiv:2611.08615`), we trained `Qwen/Qwen2.5-1.5B-Instruct` (`r=16` LoRA, 28 steps Dr. GRPO, `G=3` swarms/maze, `6.5 min` on a free Tesla T4) **exclusively on `N=2` swarms** across 20 training trees from `HuggingFaceSwarms/s3-maze`, then evaluated zero-shot team-size scaling (`N=2 → N=4 → N=6`) and **1.58-bit `ospop` ternary MARL diffs** on 12 held-out trees (24 episodes each):

| Regime (12 unseen `s3-maze` trees, 24 ep each) | Solve Rate | Mean Steps | Redundancy | Posts / ep | Mean Reward |
|---|---:|---:|---:|---:|---:|
| `1. FP16 Base Solo (N=1)` | 33.3% | 10.3 | 56.0% | 0.0 | +0.641 |
| `2. FP16 Base Shared-Board (N=2)` | 29.2% | 10.6 | 67.6% | 18.3 | +0.261 |
| `3. FP16 Base Uncoord Best-of-4 (N=4)` | 50.0% | 8.8 | 74.7% | 0.0 | +0.792 |
| `4. FP16 Base Shared-Board (N=4)` | 33.3% | 10.6 | 80.8% | 37.4 | −0.087 |
| `5. FP16 s³-MARL Swarm (N=2, trained)` | 91.7% | 8.0 | **34.4%** | 0.0 | +1.377 |
| `6. FP16 s³-MARL Swarm (N=4, 2× scaling)` | 95.8% | 5.7 | 50.9% | 0.0 | +1.441 |
| `7. FP16 s³-MARL Swarm (N=6, 3× scaling)` | **100.0%** | **4.7** | 55.8% | 0.0 | +1.499 |
| **`8. FP16 Base + ospop 1.58b s³-MARL Diff (N=4)`** | **100.0%** | **5.2** | **44.3%** | **0.0** | **+1.520** |
| **`9. FP16 Base + ospop 1.58b s³-MARL Diff (N=6)`** | **100.0%** | 4.9 | 59.9% | 0.0 | +1.476 |
| `10. ospop SQ+had1 (4/28) + 1.58b MARL Diff (N=4)` | 66.7% | 7.3 | 57.8% | 12.2 | +1.012 |

### MARL vs Math-RLVR Trit-Flip Anatomy & Multi-Skill `.ospop.safetensors` Stacking

- **1.58-bit ternary MARL diff beats full FP16 MARL:** At `N=4`, `FP16 Base + ospop 1.58b s³-MARL Diff` hit **`100.0%` solve** (`5.2` steps, `44.3%` redundancy, `+1.520` reward), beating dense FP16 MARL (`95.8%`, `5.7` steps, `50.9%` redundancy, `+1.441` reward) while cutting patch storage **88.4% vs FP16**.
- **Behavioral note:** Under the spam-penalized cooperative reward, `s³`-MARL eliminated zero-shot shared-board chatter (`37.4 → 0.0` posts/ep) and learned silent, non-backtracking divergent tree exploration that scales cleanly from `N=2` (`91.7%`) to `N=6` (`100.0%`, `4.7` steps).
- **Global MARL trit-flip rate:** `0.054%` (`0.00000%` direct `+1 ↔ -1` sign flips). Attention again flipped **2.75× more than `down_proj`**: `o_proj` `0.077%` ≈ `k_proj` `0.077%` > `q_proj` `0.075%` > `v_proj` `0.066%` > `up_proj` `0.063%` ≈ `gate_proj` `0.063%` ≫ `down_proj` `0.028%`.
- **Disjoint depth bands + near-exact orthogonality:** Math RLVR peaked in **`L12–L14`**, whereas cooperative MARL peaked deeper in **`L14–L19`** (`L14: 0.059%`, `L19: 0.059%`, `L16: 0.058%`, `L18: 0.058%`, `L17: 0.057%`). Even on shared Layer 14, the two RL updates are nearly orthogonal (`cos(ΔW_math, ΔW_marl) = -0.00015` on `o_proj`, `+0.00038` on `down_proj`).
- **Direct Rust `ospop v1.2.0` CLI verification (`ospop.delta.pack5.v1`):**
  - `ospop --file ospop_s3_marl_layer14.safetensors pack-delta --base layer14.o_proj.base --target layer14.o_proj.s3_marl --group-size 128 --out layer14_o_proj_s3_marl.ospop.safetensors`: `15,478 B` vs `262,144 B` F32 (**94.1% smaller vs F32, 88.2% vs FP16**), `energy_retained = 82.3%`, `patched_mse = 1.940e-10`, `round_trip = true`.
  - Multi-skill patch stacking (`apply-delta --patch layer14_o_proj_grpo.ospop.safetensors --patch layer14_o_proj_s3_marl.ospop.safetensors`): `stacked 2 patch(es) (30,956 B total), applied_delta_mse = 4.688e-9, ok = true`.
- **Public dataset & portable patches:** `https://huggingface.co/datasets/eightb/omnispherepop-benchmarks`

---

## 6. `Qwen/Qwen3-1.7B` Live Dual-Skill Stacking (`W_base + Δ_math_1.58b + Δ_marl_1.58b`) & Information-Gain MARL

To test **live end-to-end multi-skill patch stacking** on a newer architecture (`Qwen/Qwen3-1.7B`, 28 layers, `hidden=2048`, QK-Norm, `enable_thinking=False`), we trained two independent 1.58-bit `.ospop.safetensors` skill patches from the frozen FP16 base on a free Tesla T4 (`37.9 min` total, `0.00 CU`) — **Countdown Math Dr. GRPO** (`42 steps`) and **Information-Gain Shared-Board MARL** (`24 steps`, `N=2`, causal board-utility shaping) — and evaluated the full 2×2 single-patch + dual-stack matrix:

| Model Configuration (`Qwen/Qwen3-1.7B`) | Countdown Acc (48) | 3-Num | 4-Num (0-shot) | `s3-maze` `N=4` Solve | `s3-maze` `N=6` Solve | `N=4` Steps |
|---|---:|---:|---:|---:|---:|---:|
| `FP16 Base` | 25.0% | 45.8% | 4.2% | 37.5% *(shared-board)* | — | 9.1 |
| `FP16 Math Dr. GRPO` (dense) | 37.5% | 58.3% | 16.7% | — | — | — |
| `FP16 InfoGain-MARL` (dense) | — | — | — | 54.2% *(N=2: 54.2%)* | — | 8.0 |
| `Base + Δ_math_1.58b` *(Math-only patch)* | **33.3%** | **50.0%** | **16.7%** | 41.7% *(cross)* | — | 9.1 |
| `Base + Δ_marl_1.58b` *(MARL-only patch)* | 31.2% *(cross)* | 54.2% | 8.3% | **50.0%** | **50.0%** | **8.0** |
| **`DUAL-STACK: Base + Δ_math_1.58b + Δ_marl_1.58b`** | **33.3%** *(0.0 pp loss)* | **50.0%** | **16.7%** | **50.0%** *(0.0 pp loss)* | **50.0%** *(0.0 pp loss)* | **8.0** |

**Key findings on `Qwen/Qwen3-1.7B`:**
- **Literal `0.00 pp` dual-skill interference across BOTH tasks:** Stacking `Δ_math_1.58b + Δ_marl_1.58b` onto a single `Qwen3-1.7B` base reproduced **exact** single-patch Countdown accuracy (`33.3%`, `50.0%` 3-num, `16.7%` 4-num — **4× base zero-shot 4-num transfer**) AND **exact** single-patch `s3-maze` swarm performance (`50.0%` at `N=4` & `N=6`, `8.0` steps).
- **Full 28-layer (196-matrix) patch orthogonality:** Measured across all 1.42B linear weights of `Qwen3-1.7B`, **`global cos(Δ_math_1.58b, Δ_marl_1.58b) = -0.00001`** (`mean |layer cos| = 0.00022`, `max |layer cos| = 0.00086`).
- **Trit-flip anatomy:** Math RLVR flipped `0.044%` of trits (`0.00000%` direct sign flips, `83.0%` delta energy retained); Info-Gain MARL flipped `0.064%` (`0.00000%` sign flips, `82.1%` energy retained).
- **Information-Gain MARL diagnostic:** Unlike flat post penalties that silenced Qwen2.5 (`0.0` posts/ep), Info-Gain MARL preserved verbal board usage (`15.5` posts/ep at `N=2`, `4.5` unique room alerts; `30.5` posts/ep at `N=4`) while boosting shared-board solve rate `37.5% → 54.2%` (`+16.7 pp`). With only `8/24` gradient updates having within-group reward variance on `N=2`, `causal_avoid` remained `0.00/ep` post-MARL (vs `1.83/ep` on base) — indicating higher rollout diversity (`G ≥ 6` or `N=3`) is needed to drive explicit causal dead-end avoidance.
- **Direct Rust `ospop v1.3.0` triple-stack verification (Math RLVR + InfoGain MARL + Ablagent/DWMIP):**
  - `ospop dwm --tensor layer14.o_proj.base --rows 256 --alpha 0.6 --out qwen3_layer14_o_proj_dwm.ospop.safetensors`: `attenuation 60.0%` (`1.58b patch 46.0%`), `rel_frob = 0.094`, `replay_ok = true`, `gate = eligible`, `authorization = not_granted`, `trit_flip = 3.758%` (`0` sign flips), `15,478 B`.
  - `ospop apply-delta --tensor layer14.o_proj.base --patch qwen3_layer14_o_proj_math.ospop.safetensors --patch qwen3_layer14_o_proj_infogain_marl.ospop.safetensors --patch qwen3_layer14_o_proj_dwm.ospop.safetensors`: **`stacked 3 patch(es) (46,434 B total vs 262,144 B f32, 82.3% smaller for all 3 skills combined), ok = true`**.

---

## 7. `Qwen/Qwen3-1.7B` Any-Rate 2-Plane (`2611.34402`), NAPO Hard-Prompt RLVR (`2611.02747`), & PACE Strict Compute Parity (`2611.17610`)

Measured on a free Tesla T4 (`30.0 min`, `0.00 CU`) across all 28 layers (`196` linears), 48 held-out Countdown tasks, and 12 unseen `HuggingFaceSwarms/s3-maze` trees:

### A. Full `28/28` Zero-Shot Any-Rate Progressive Residual Ternary (`arXiv:2611.34402`)
| Configuration (`Qwen/Qwen3-1.7B`, all 28 layers) | Bit-Rate | Mean Weight MSE | `KL_28` | Countdown Acc |
|---|---:|---:|---:|---:|
| `FP16 Base` | 16.0 bpw | 0.0 | 0.00 | 25.0% |
| `Any-Rate 1-Plane Plain` | 1.6 bpw | `2.341e-4` | 14.03 | 0.0% |
| `Any-Rate 2-Plane Plain` | 3.2 bpw | `5.928e-5` *(3.95× lower)* | 15.20 | 0.0% |
| `Any-Rate 1-Plane + Had1` | 1.6 bpw | `2.216e-4` | 15.29 | 0.0% |
| `Any-Rate 2-Plane + Had1` | 3.2 bpw | **`5.092e-5`** *(4.35× lower)* | **13.65** | 0.0% |

*Scientific takeaway:* While 2-plane progressive residual ternary + Hadamard cuts mean weight MSE **4.35×** (and **10.77×** at 3 planes in Rust `ospop any-rate`), QK-Norm `Qwen3-1.7B` still needs activation-aware SmoothQuant/Hessian scaling to cross the full `28/28` zero-shot accuracy cliff.

### B. NAPO Hard-Prompt RLVR (`arXiv:2611.02747`, 50% 4-Num + 50% 3-Num, 36 steps)
| Configuration (48 held-out Countdown tasks) | ALL Acc | 3-Num | 4-Num (Hard) | Format | Mean Tokens |
|---|---:|---:|---:|---:|---:|
| `FP16 Base` | 25.0% | 45.8% | 4.2% | 27.1% | 131.9 |
| `FP16 NAPO Hard-Prompt RLVR` (`5` zero-groups rescued) | 31.2% | 50.0% | 12.5% | 52.1% | 104.3 |
| **`Base + ospop 1-Plane NAPO Diff` (`1.6 bpw`, −88.4% vs FP16)** | **35.4%** *(+4.2 pp vs FP16!)* | **50.0%** | **20.8%** *(5.0× base!)* | **54.2%** | **101.5** |
| `Base + ospop Any-Rate 2-Plane NAPO Diff` (`3.2 bpw`) | 31.2% | 45.8% | 16.7% | 50.0% | 102.7 |

*Third independent confirmation of 1.58-bit RLVR denoising:* 1-plane (`1.6 bpw`) outperformed both dense FP16 NAPO (`35.4%` vs `31.2%`, **+8.3 pp on hard 4-num**) and 2-plane (`31.2%`), because Plane 1 keeps coherent policy-gradient updates while thresholding away low-magnitude RL noise that Plane 2 starts re-introducing!

### C. PACE Strict 36-Call Compute Parity (`arXiv:2611.17610`, 12 unseen `s3-maze` trees)
Every regime received the **exact same 36 agent-call budget per episode**:

| Regime (36 agent calls / episode) | Solve Rate | Mean Steps | Redundancy | Posts / ep |
|---|---:|---:|---:|---:|
| `1. PACE Base Solo Extended (N=1 × 36 steps)` | 41.7% | 22.7 | 50.7% | 0.0 |
| `2. PACE Base Best-of-3 (N=3 × 12 steps)` | 41.7% | 8.7 | 75.0% | 0.0 |
| `3. PACE Base Shared-Board (N=3 × 12 steps)` | 25.0% | 10.1 | 74.8% | 29.8 *(23.7 dup)* |
| `4. PACE FP16 Causal-MARL (N=3 × 12 steps)` | **50.0%** *(+8.3 pp > parity!)* | **8.0** | 74.4% | 23.0 |
| **`5. PACE Base + 1.58b Causal-MARL Diff (N=3 × 12 steps)`** | **50.0%** *(exact FP16 match!)* | **8.0** | 74.4% | 23.0 |

*Direct Rust `ospop v1.4.0` verification:*
- `ospop --file ospop_qwen3_dual_layer14.safetensors any-rate --tensor layer14.o_proj.base --planes 3 --hadamard`: `46,090 B` vs `131,072 B` fp16, Plane 1 `1.740e-4` → Plane 2 `3.957e-5` (**4.40× lower MSE**) → Plane 3 `1.615e-5` (**10.77× lower MSE**), `round_trip = true`.
- `ospop --file ospop_qwen3_dual_layer14.safetensors apply-delta --tensor layer14.o_proj.base --patch math --patch marl --patch dwm --jnsp`: `stacked 3 patch(es) (46,434 B total), max_|cos| 0.00529 -> 0.00530, mean_energy_preserved 100.00%, order_invariant = true`.

---

## 8. `Qwen/Qwen3-1.7B` GSQ (`2604.18556`), RCO (`2605.00649`), Zero-Shot `28/28` Cliff Breakthrough, & TTT-Consolidate (`2611.02104`)

Measured on a free Tesla T4 (`11.6 min`, `0.00 CU`) across all 28 layers (`196` linears) and 48 held-out Countdown tasks, directly testing ISTA-DASLab's **GSQ** (`arXiv:2604.18556`), **RCO** mixed bit-allocation (`arXiv:2605.00649`), SmoothQuant+Hadamard+Any-Rate 2-plane fusion, and **TTT-Consolidate** (`arXiv:2611.02104`):

### A. Breaking the Full `28/28` Zero-Shot Accuracy Cliff on `Qwen/Qwen3-1.7B` (Zero Training)
| Configuration (`Qwen/Qwen3-1.7B`, ALL 28/28 layers, 0-shot PTQ) | Avg Bit-Rate | `KL_28` | Countdown Acc | 3-Num | 4-Num | Format |
|---|---:|---:|---:|---:|---:|---:|
| `FP16 Base` | 16.0 bpw | 0.000 | 25.0% | 45.8% | 4.2% | 27.1% |
| `Any-Rate 2-Plane + Had1` *(Section 7A, NO SmoothQuant)* | 3.2 bpw | 13.650 | 0.0% | 0.0% | 0.0% | 0.0% |
| `Full 28/28 SQ(0.5) + Had1` | 1.6 bpw | 10.937 | 0.0% | 0.0% | 0.0% | 0.0% |
| `Full 28/28 GSQ Output-Aware` (`arXiv:2604.18556`) | 1.6 bpw | **10.159** | 0.0% | 0.0% | 0.0% | 0.0% |
| `RCO Exact-Budget Mixed Any-Rate + SQ + Had1` *(14 sensitive 2-plane + 14 insensitive 1-plane)* | 2.4 bpw | **9.585** | 0.0% | 0.0% | 0.0% | **12.5%** |
| **`Full 28/28 Any-Rate 2-Plane + SQ(0.5) + Had1` (ZERO training!)** | **3.2 bpw** | **8.512** | **20.8%** *(83.2% of FP16!)* | **37.5%** | **4.2%** | **22.9%** |

- **Per-layer RCO sensitivity map of `Qwen/Qwen3-1.7B`:** Layer 12 (`KL=11.77`), Layer 9 (`7.97`), Layer 0 (`7.60`), Layer 18 (`7.44`), and Layer 11 (`5.33`) dominate PTQ sensitivity — **100× more sensitive** than late layers like Layer 20 (`0.041`), Layer 24 (`0.109`), and Layer 23–25 (`0.151–0.154`).
- **Key breakthrough:** Adding per-channel `SmoothQuant(α=0.5)` scaling before `Any-Rate 2-Plane + Had1` (`3.2 bpw`) slashed `KL_28` from `13.65 → 8.51` and shattered the full `28/28` zero-shot accuracy cliff on `Qwen3-1.7B` (`0.0% → 20.8%` = **83.2% of FP16 Countdown accuracy with ZERO recovery training**).

### B. TTT-Consolidate (`arXiv:2611.02104`): Self-Verified Test-Time Consolidation vs 1.58b Patching
| Regime (48 Countdown tasks, ZERO external labels) | Acc (48) | 3-Num | 4-Num | Format | Wall Time |
|---|---:|---:|---:|---:|---:|
| `FP16 Base` (greedy) | 25.0% | 45.8% | 4.2% | 27.1% | 29.5s |
| `Self-Verified Trajectory Discovery` (`pass@6`, AST verifier) | *47.9% (23/48)* | *79.2%* | *16.7%* | — | 315.4s |
| **`FP16 TTT-Consolidate` (`24` LoRA SFT steps on 23 self-verified traces)** | **37.5%** *(+12.5 pp!)* | **58.3%** | **16.7%** *(4× base)* | **39.6%** | **10.4s** |
| `Base + ospop 1-Plane 1.58b TTT-Consolidate Patch` (`1.6 bpw`) | 25.0% | 45.8% | 4.2% | 25.0% | — |

- **Scientific contrast (RLVR vs SFT/TTT in 1.58-bit):** Whereas 1-plane `1.6 bpw` patching *denoises and beats FP16* for RLVR/NAPO updates (`35.4%` vs `31.2%`), fast 24-step SFT consolidation (`10.4s`) encodes fine-grained memorized trajectory shifts (`0.153%` trit flip, `0` sign flips) whose small-magnitude tail (`41.1%` zeroed by 1-plane thresholding) carries the consolidation gain — confirming that RLVR updates are inherently more 1-plane ternary-compressible than short-horizon SFT updates.

### C. Direct Rust `ospop v1.5.0` Verification (`loopkit` + 4-Patch JNSP Stack)
- `ospop --file ospop_qwen3_ttt_layer14.safetensors pack-delta --base layer14.o_proj.base --target layer14.o_proj.ttt`: `15,478 B` vs `262,144 B` f32 (`94.1%` smaller vs f32, `88.2%` vs fp16), `energy_retained = 82.0%`, `round_trip = true`.
- **4-Patch JNSP Stack (`Math RLVR + InfoGain MARL + Ablagent DWM + TTT-Consolidate`)**: `ospop apply-delta --jnsp` stacked all 4 independent `.ospop.safetensors` patches in **`61,912 B` total** (76.4% smaller than ONE dense FP32 tensor!), `max_|cos| = 0.00530`, `mean_energy_preserved = 100.00%`, `order_invariant = true`.
- **LoopKit Ratchet + `llm-wiki` Graph (`ospop loop --goal quantize|dwm --wiki`) on `Qwen3-1.7B` `layer14.o_proj.base`**:
  - Quantize ratchet: `7` steps, `5` frozen `KEEP` (`1.774e-4 → 1.615e-5` = **10.98× MSE reduction**), `2` dead-ends recorded (`qdelta-A6P-L4`, `qdelta-A6P-L6-hadamard`).
  - DWM ratchet: `6` steps, `4` frozen `KEEP` (`α = 0.25 → 0.75`, `post_158b_attenuation = 54.2%`, `drift = 0.208`), and **automatically `BLOCKED` `α = 0.90` & `1.00`** via the `arXiv:2611.00665` `deployed_precision_audit=FAIL` gate!

---

## 9. `Qwen/Qwen3-1.7B` Sub-3-Bit RCO Pareto Cliff (Causal Control) & RLVR vs TTT-Consolidate Any-Rate Compressibility Law

Measured on a free Tesla T4 (`13.9 min`, `0.00 CU`, `results_run7_rco_ttt.json` on `eightb/omnispherepop-benchmarks`) across all 28 layers (`196` linears) and 48 held-out Countdown tasks:

### A. Exact RCO Minimum Bit-Rate Pareto Sweep (`2.00 → 3.20 bpw`, ALL `28/28` layers, ZERO training)
Top-`k` RCO-sensitive layers (`[12, 9, 0, 18, 11, 15, 13, 5, ...]`) receive **Any-Rate 2-Plane + SQ(0.5) + Had1 (`3.2 bpw`)**; the remaining `28 − k` least-sensitive layers (`[..., 20, 24, 25, 23]`) receive **1-Plane + SQ(0.5) + Had1 (`1.6 bpw`)**:

| Allocation (`Qwen/Qwen3-1.7B`, ALL 28/28 layers, 0-shot) | 2-Plane Layers | Avg bpw | `KL_28` | Countdown Acc | 3-Num | 4-Num | Format |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP16 Base` | — | 16.00 | 0.000 | 25.0% | 45.8% | 4.2% | 27.1% |
| `rco_top_7` | 7 / 28 | 2.00 | 11.776 | 0.0% | 0.0% | 0.0% | 0.0% |
| `rco_top_14` | 14 / 28 | 2.40 | 9.585 | 0.0% | 0.0% | 0.0% | 12.5% |
| `rco_top_18` | 18 / 28 | 2.63 | 8.173 | 0.0% | 0.0% | 0.0% | 14.6% |
| **`rco_top_21` *(phase transition!)*** | **21 / 28** | **2.80** | **6.283** | **14.6%** | **25.0%** | **4.2%** | **33.3%** |
| *`control_reverse_bottom_21` (CAUSAL CONTROL)* | *21 / 28 (reverse)* | *2.80* | *13.321* | *0.0%* | *0.0%* | *0.0%* | *0.0%* |
| **`rco_top_24` *(sub-3-bit parity!)*** | **24 / 28** | **2.97** | 11.494 | **20.8%** | **33.3%** | **8.3%** *(2× base!)* | **27.1%** |
| `all_28_two_plane` | 28 / 28 | 3.20 | 8.512 | 20.8% | 37.5% | 4.2% | 22.9% |

- **Causal proof of RCO sensitivity ordering:** At the exact same `2.80 bpw` budget, allocating 2 planes to the top-21 RCO layers achieves **`KL = 6.283`, `14.6%` acc, `33.3%` fmt**, whereas allocating 2 planes to the bottom-21 layers collapses completely (`KL = 13.321`, `0.0%` acc, `0.0%` fmt, `11.5` tokens).
- **Sub-3-bit zero-shot reasoning (`2.97 bpw`):** Keeping the 4 least-sensitive layers (`L20, L24, L25, L23`) at `1.6 bpw` matches full `3.20 bpw` accuracy (`20.8%`) and doubles FP16 base on 4-number tasks (`8.3%` vs `4.2%`) with **zero training**.

### B. RLVR vs SFT / TTT-Consolidate Compressibility Split (`arXiv:2611.02104` + `arXiv:2611.34402`)
All rows compress the **exact same** 24-step (`10s`) self-verified `TTT-Consolidate` delta (`ΔW_ttt = W_ttt − W_base`, `23/48` self-discovered traces, zero ground-truth labels):

| Patch Encoding for `ΔW_ttt` (`Qwen/Qwen3-1.7B`) | bpw | Energy Retained | Countdown Acc | 3-Num | 4-Num | Format |
|---|---:|---:|---:|---:|---:|---:|
| `FP16 Base` (no patch) | — | — | 25.0% | 45.8% | 4.2% | 27.1% |
| `1-Plane Plain` | 1.6 | 82.1% | 25.0% | 45.8% | 4.2% | 25.0% |
| **`1-Plane + Had1` *(Walsh-Hadamard alone: +6.2 pp!)*** | **1.6** | 81.1% | **31.2%** | **58.3%** | 4.2% | 31.2% |
| `Any-Rate 2-Plane Plain` | 3.2 | 96.2% | 31.2% | 50.0% | **12.5%** | 31.2% |
| **`Any-Rate 2-Plane + Had1` *(−80% vs FP16!)*** | **3.2** | 95.7% | **35.4%** *(+10.4 pp)* | **58.3%** | **12.5%** | **37.5%** |
| **`Any-Rate 3-Plane + Had1` *(−70% vs FP16!)*** | **4.8** | **98.2%** | **37.5%** *(+12.5 pp)* | **62.5%** *(FP16 parity!)* | **12.5%** | **39.6%** |
| `FP16 TTT-Consolidate Dense` | 16.0 | 100.0% | 39.6% | 62.5% | 16.7% | 41.7% |

- **Practical `ospop` compression law:**
  - **RLVR / GRPO / NAPO / MARL patches:** `1-plane` (`1.6 bpw`, `ospop pack-delta`) is optimal — thresholding denoises noisy policy gradients and *beats* FP16 (`35.4%` vs `31.2%`).
  - **SFT / TTT-Consolidate patches:** Walsh-Hadamard pre-rotation (`+6.2 pp` at `1.6 bpw`!) + Any-Rate multi-plane residuals (`ospop any-rate --planes 2|3 --hadamard`) monotonically recover the fine-grained memorized trajectory tail (`25.0% → 31.2% → 35.4% → 37.5%`).
