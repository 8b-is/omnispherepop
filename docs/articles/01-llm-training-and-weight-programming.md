# From Floating-Point Blobs to Weight Programming: An ELI5 → SOTA Guide to LLM Training & 1.58-Bit Diffs

> **TL;DR:** Modern LLMs spend 16–32 bits per weight on numbers that behave like 3-way switches (`{-1, 0, +1}`). **Weight programming** treats neural checkpoints like source code: inspectable, rotatable (Walsh-Hadamard), diffable (`trit-diff`), stackable (`.ospop.safetensors`), and reversible with cryptographic receipts.

---

## 1. ELI5: How an LLM Actually Learns

Picture a giant mixing console with **1.5 billion dimmer switches** (floating-point weights):

1. **Pre-training (Next-Token Prediction):** You show the console trillions of words and nudge every dimmer switch slightly via backpropagation until it predicts the next word accurately. Now it knows language, code, and world knowledge — stored as dense FP16/BF16 matrices (`2.6 GB` for a 1.5B model).
2. **SFT (Supervised Fine-Tuning):** You show curated prompt-response pairs so the console learns chat formatting and instruction following.
3. **RLVR (Reinforcement Learning with Verifiable Rewards — e.g. Dr. GRPO):** Instead of copying human answers, the model generates $G$ candidate solutions, an **exact programmatic verifier** (an arithmetic AST evaluator, unit-test suite, or formal checker) scores each rollout binary `+1 / 0`, and unbiased group-relative policy gradients push the weights toward reasoning paths that *actually verify*.
4. **Cooperative MARL (e.g. `s³` Multi-Agent Swarms):** Multiple small models act together in a shared environment (like `HuggingFaceSwarms/s3-maze`) and receive a shared team reward for solving faster with less duplicate work.

---

## 2. The Shocking Discovery Inside RLVR & MARL Weights

When you train a `1.5B` model with RLVR (Countdown math) or Cooperative MARL (`s³-maze`) and inspect the weights through Omnispherepop's **ternary lens** (`ospop trit-diff`), something remarkable falls out:

- **99.9% of trits never even change state.** Across all 1.31B linear weights of `Qwen2.5-1.5B-Instruct`, Math RLVR flipped only **`0.115%`** of trits and Cooperative MARL flipped only **`0.054%`** — with **`0.00000%` direct `+1 ↔ -1` sign flips**!
- **Attention projections do ~2.7× the heavy lifting:** `k_proj`, `q_proj`, and `o_proj` flip nearly 3× as often as MLP `down_proj`.
- **Different skills live in orthogonal subspaces:** Math RLVR peaked in `L12–L14` while Cooperative MARL peaked in `L14–L19`, and even on shared Layer 14 their weight deltas had cosine similarity **`|cos| < 0.0004`**.

---

## 3. Why 1.58-Bit Ternary Diffs Beat Dense FP16 Updates

Traditional weight deployment ships a whole new 2.6 GB checkpoint (or an FP16 LoRA adapter) for every skill. **Weight programming** instead quantizes the *delta* $\Delta W = W_{\text{RL}} - W_{\text{base}}$ into groupwise 1.58-bit trits (`Δ = 0.7 · mean|ΔW|`, packed **5 trits per byte = 1.6 bpw**):

$$W_{\text{patched}} = W_{\text{base}} + \text{ospop}_{1.58\text{b}}(\Delta W)$$

Empirically on `Qwen/Qwen2.5-1.5B-Instruct` (see [`docs/BENCHMARKS.md`](../BENCHMARKS.md)):
- **Countdown Math RLVR:** `FP16 Base` (`12.5%`) → `FP16 Dr. GRPO` (`20.8%`) → **`FP16 Base + ospop 1.58b Diff` (`25.0%`, `100%` format, −88.4% storage)**.
- **`s³` Cooperative MARL (`N=4`):** `FP16 Base Shared-Board` (`33.3%`) → `FP16 MARL` (`95.8%`) → **`FP16 Base + ospop 1.58b MARL Diff` (`100.0%`, `5.2` steps, −88.4% storage)**.

Thresholding `ΔW` at `0.7 · mean|ΔW|` acts as a **natural policy-gradient denoiser**: it keeps the `~82%` of coherent update energy while zeroing low-magnitude gradient noise!

---

## 4. Smoothing Outliers Before Quantizing (Walsh-Hadamard + SmoothQuant)

Why does naive full-model 1.58-bit PTQ collapse on base LLMs? **Outlier channels.** A handful of giant weights inflate `mean|w|` and crush normal weights into zero.

Two orthogonal pre-transforms fix this without retraining:
1. **Walsh-Hadamard Rotation (`--hadamard` / `--hadamard-2d`):** Multiply by the orthonormal self-inverse Walsh-Hadamard matrix $H_{128}$ ($H^T H = I$, $O(N \log N)$ with only adds/subtracts!). Spikes smear evenly across all 128 elements of the group — cutting `k=8/28` PTQ KL **13×** (`2.59 → 0.20`).
2. **SmoothQuant + Hadamard Fusion (`SQ(α=0.5) + had1`):** Migrate activation variance into weights ($s_j = \max|X_j|^{0.5} / \max|W_j|^{0.5}$) right before `W H` — slashing full `28/28` zero-shot 1.6-bpw KL **4.0×** (`11.76 → 2.94`).

---

## 5. Try It Yourself in 30 Seconds

```bash
ospop inspect
ospop quantize --group-size 128 --hadamard --eli5
ospop --file ckpt.safetensors trit-diff --base layer14.o_proj.base --target layer14.o_proj.grpo
ospop --file ckpt.safetensors pack-delta --base layer14.o_proj.base --target layer14.o_proj.grpo --out math.ospop.safetensors
ospop --file ckpt.safetensors apply-delta --tensor layer14.o_proj.base --patch math.ospop.safetensors --patch marl.ospop.safetensors
```
