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
