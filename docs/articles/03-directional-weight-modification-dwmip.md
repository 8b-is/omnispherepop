# Evidence-First Directional Weight Modification (DWM / DWMIP) + 1.58-Bit Patching

> Omnispherepop integrates the core **DWMIP** (Domain Weight Modification Interchange Protocol) math and fail-closed verification discipline pioneered by [`Blackfrost-AI/Ablagent`](https://github.com/Blackfrost-AI/Ablagent) (Apache-2.0) directly into zero-unsafe Rust (`ospop-core::dwm`, `ospop dwm`, `ospop_dwm`), and bridges directional weight surgery directly to portable **1.58-bit `.ospop.safetensors` patches**.

---

## 1. What is Directional Weight Modification (DWM)?

Many behavioral features in transformer residual streams (refusal directions, style axes, sycophancy, domain priors) are approximately **linear directions** $\hat{d} \in \mathbb{R}^{d_{\text{out}}}$ ($\|\hat{d}\|_2 = 1$).

Given a dense weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and a unit-normalized bound direction $\hat{d}$:

- **Output-space projection (`dense.rank_one_output.v0`, Ablagent reference):**
  $$W' = W - \alpha \, \hat{d}(\hat{d}^T W)$$
  At $\alpha = 1.0$, $\hat{d}^T W' = 0$ identically — removing 100% of the matrix's output projection along $\hat{d}$ while leaving every orthogonal direction untouched!
- **Input-space projection (`dense.rank_one_input.v0`):**
  $$W' = W - \alpha \, (W \hat{d}) \hat{d}^T$$

---

## 2. Why "Evidence-First" & Fail-Closed Matter

Running an ad-hoc abliteration script without contracts silently breaks across architectures (GQA, fused QKV, MoE routers, tied embeddings) and leaves no record of what changed.

Following Ablagent's **DWMIP** discipline, `ospop dwm` enforces 5 strict steps:
1. **Explicit Binding (`dwmip.bound-direction.v0`):** Validates exact matrix dimensions, finite values, and unit norm (`|‖d̂‖₂ - 1.0| ≤ 1e-5`) and hashes both the base tensor and bound direction.
2. **Exact Projection:** Applies `W' = W - α d̂ (d̂ᵀ W)` (or input-space) in FP64 accumulation to avoid cancellation drift.
3. **Independent Replay Verification:** Replays the transform from immutable `W` and asserts `replay_max_abs_err <= 1e-6`.
4. **Ternary Anatomy & 1.58-Bit Patch Bridge:** Audits how many trits flipped (`trit_flip_rate`, `trit_sign_flips`), packs $\Delta W = W' - W$ into a portable `.ospop.safetensors` 5-trit patch, and measures **`post_158b_attenuation`** (how much of the directional removal survives 1.58-bit compression!).
5. **Fail-Closed Policy Gate (`dwmip.eligibility-decision.v0`):** Checks `structural_replay`, `directional_attenuation`, and `perturbation_bound` (`rel_frobenius_delta`). With `--strict-gate`, the gate **fails closed (`status: "blocked"`, exit status `2`)** unless external behavioral/redline holdout evidence is attached — and `authorization` always stays `"not_granted"` because structural verification is never publication approval.

---

## 3. Running DWM via CLI & MCP

```bash
# Inspect and run DWM on the deterministic demo tensor
ospop dwm --tensor layer.weight --alpha 0.6 --eli5

# Run DWM on a real safetensors checkpoint and export a stackable 1.58-bit patch
ospop --file model.safetensors dwm \
  --tensor layer14.o_proj.base \
  --rows 256 \
  --alpha 0.8 \
  --axis output \
  --out layer14_dwm.ospop.safetensors

# Fail-closed release gate check (exits 2 — blocked without external behavioral redlines)
ospop --file model.safetensors dwm \
  --tensor layer14.o_proj.base \
  --rows 256 \
  --alpha 0.8 \
  --strict-gate

# Stack a 1.58-bit DWM patch with a 1.58-bit RLVR skill patch!
ospop --file model.safetensors apply-delta \
  --tensor layer14.o_proj.base \
  --patch math.ospop.safetensors \
  --patch layer14_dwm.ospop.safetensors
```
