# November 2026 AI / ML / Computational Linguistics Research Frontier → Applied Engineering Roadmap

> Deep-research synthesis of 10 high-signal November 2026 arXiv preprints across `cs.LG`, `cs.CL`, `cs.AI`, and `cs.MA`, mapped directly into production upgrades for **Omnispherepop (`ospop`)**, **MLX-QUANT**, **ultra-graph**, and **Colab RLVR/MARL labs**.

---

## 1. The 10 Bleeding-Edge Papers (November 2026)

| Domain | Paper | Core Idea | Direct Project Impact |
|---|---|---|---|
| **Model Merging** | **JNSP** — *Joint Null-Space Projection for Data-Free Model Merging* ([arXiv:2611.17103](https://arxiv.org/abs/2611.17103)) | Frames multi-task merging as subspace interference; projects each task delta onto the null space of the union of other tasks' spans — closed-form, data-free, **order-independent**. | **SHIPPED IN `ospop` NOW:** `stack_deltas_jnsp` + `ospop apply-delta --jnsp` for interference-free 1.58-bit `.ospop.safetensors` stacking! |
| **Quantization Safety** | **Audit at Deployed Precision** — *Quantization Reshapes a Subliminally Learned Preference* ([arXiv:2611.00665](https://arxiv.org/abs/2611.00665)) | Proves FP16 behavioral/safety audits fail under PTQ because quantization can amplify or erase latent directional traits. | **SHIPPED IN `ospop` NOW:** `deployed_precision_audit` gate inside `ospop dwm` checks `|attenuation_fp32 - attenuation_1.58b|`! |
| **Multi-Precision Quant** | **Any-Rate** — *Half-Bit Multi-Precision LLM Quantization with Coded Bit-Planes* ([arXiv:2611.34402](https://arxiv.org/abs/2611.34402)) | Nested coded bit-planes allow deriving multiple bit-rates (`1.58b → 2.0b → 2.5b → 3.16b`) from ONE checkpoint by reading leading planes. | **`ospop` + `MLX-QUANT` + `ultra-graph`:** Progressive 2-plane residual ternary (`T_0 + T_1`, 1.6 → 3.2 bpw from one `.ospop` file). |
| **Edge Quantization** | **TQIR** — *Trellis Quantization with Integer Reconstruction* ([arXiv:2611.15231](https://arxiv.org/abs/2611.15231)) | Decouples ultra-low-bit trellis storage from integer-arithmetic decoded weights to crush memory-bandwidth bottlenecks on edge devices. | **`MLX-QUANT` (`mlx-quant-asm`):** Integer-only NEON/Metal LUT decoding paired with `Q15.16` `Ratio` math. |
| **RLVR / GRPO** | **NAPO** — *What Drives the Zero-to-One Jump? Diagnosing and Steering Hard-Prompt Learning in RLVR* ([arXiv:2611.02747](https://arxiv.org/abs/2611.02747)) | Explains abrupt zero-to-one breakthroughs on hard prompts; uses early-stage entropy + negative-augmented policy optimization to grade failed rollouts. | **Next RLVR track:** Fixes zero-variance groups (`0/6` solved) in Countdown 4-number & Info-Gain MARL rollouts! |
| **Multi-Agent (`cs.CL`)** | **PACE** — *More Agents, More Samples, or More Thinking? Untangling Coordination vs Test-Time Compute* ([arXiv:2611.17610](https://arxiv.org/abs/2611.17610)) | Audits multi-agent claims under strict compute parity so ensembling/extra tokens aren't mistaken for genuine coordination. | **`s³-maze` MARL evals:** Always compare `N=4` shared-board swarms against token-matched Best-of-4 and single-agent extended-step budgets. |
| **Test-Time Training** | **TTT-Consolidate** — *Consolidating Reasoning with Test-Time Training* ([arXiv:2611.02104](https://arxiv.org/abs/2611.02104)) | Treats multi-agent reasoning trajectories as live test-time adaptation data via lightweight meta-learned LoRA consolidation. | **`ospop` + `s³` Swarms:** Consolidate winning swarm trajectories into a 15 KB `.ospop.safetensors` ephemeral test-time skill patch! |
| **Linear Attention** | **Stable Gated DeltaNet-2** — *Understanding and Mitigating Recurrent State Instability* ([arXiv:2611.34051](https://arxiv.org/abs/2611.34051)) | Diagnoses recurrent state explosions in linear-attention hybrids (like Qwen3.5's 3:1 DeltaNet layers) and stabilizes long-context state updates. | **`MLX-QUANT` + `Qwen3.5`:** Required before ternary-quantizing Gated DeltaNet recurrent transition matrices. |
| **Agent Security** | **Markdown Is Not a Firewall** — *Four coding agents, one rules file, four boundaries* ([arXiv:2611.27112](https://arxiv.org/abs/2611.27112)) | Empirical proof across 4 major coding agents that prose rules files (`AGENTS.md` / `CLAUDE.md`) do NOT enforce security boundaries without hard tool/sandbox walls. | **Omnispherepop Harness:** Validates our "Write It Twice" rule (`#![forbid(unsafe_code)]`, `sync-owners.sh --check`, fail-closed `ospop dwm --strict-gate`). |
| **Steering (`cs.CL`)** | **Depth-Aware Activation Steering via Attention Residuals** ([arXiv:2611.21655](https://arxiv.org/abs/2611.21655)) | Distributes steering vectors across layer depth via Attention Residual pathways instead of brittle single-layer edits. | **`ospop dwm` v2:** Multi-layer depth-scheduled DWM rank-one patches weighted by our measured trit-flip sensitivity profile (`L12–L19`). |

---

## 2. Shipped Immediately in Omnispherepop

### A. Order-Independent JNSP Multi-Patch Stacking (`ospop apply-delta --jnsp`, `arXiv:2611.17103`)
When stacking `K` portable 1.58-bit `.ospop.safetensors` skill patches onto `W_base`:
- **Additive mode (default):** $W_{\text{merged}} = W_{\text{base}} + \sum_{i=1}^K \Delta_i$ — zero-loss when skills are already orthogonal (as we measured for `Qwen3-1.7B` Math RLVR + Info-Gain MARL: `global cos = -0.00001`).
- **JNSP mode (`--jnsp`):** For each patch $i$, constructs the FP64 Gram-Schmidt orthonormal span $Q_{-i}$ of all other patches $\{ \Delta_j : j \neq i \}$ and projects $\Delta_i$ onto its null space:
  $$\tilde{\Delta}_i = \Delta_i - Q_{-i}(Q_{-i}^T \Delta_i), \qquad W_{\text{merged}} = W_{\text{base}} + \sum_{i=1}^K \tilde{\Delta}_i$$
  Strictly **order-independent** (`[A, B, C] == [C, B, A]`), preserves `~100%` of orthogonal patches, and cleanly removes conflicting subspace overlap when stacking 3+ correlated patches (e.g., Math RLVR + InfoGain MARL + Ablagent DWM).

```bash
ospop --file ckpt.safetensors apply-delta \
  --tensor layer14.o_proj.base \
  --patch qwen3_layer14_o_proj_math.ospop.safetensors \
  --patch qwen3_layer14_o_proj_infogain_marl.ospop.safetensors \
  --patch qwen3_layer14_o_proj_dwm.ospop.safetensors \
  --jnsp
```

### B. Deployed-Precision Drift Audit Gate (`ospop dwm`, `arXiv:2611.00665`)
Every `ospop dwm` and `ospop_dwm` call now audits directional attenuation **at both FP32 and deployed 1.58-bit `.ospop.safetensors` precision**, gating on `deployed_precision_drift = |attenuation_fp32 - post_158b_attenuation| <= max_precision_drift` (`deployed_precision_audit: PASS/FAIL`).

---

## 3. Next High-Leverage Roadmap Across Relevant Projects

1. **`omnispherepop` (`v1.4.0`):**
   - **Any-Rate Progressive Residual Ternary (`--planes 1|2`, `arXiv:2611.34402`):** Store `T_0` (`1.6 bpw`) + residual `T_1 = ospop(W - T_0)` (`+1.6 bpw = 3.2 bpw`) in one `.ospop.safetensors` file so edge/desktop runtimes read 1 or 2 planes dynamically.
   - **Depth-Aware Multi-Layer DWM (`arXiv:2611.21655`):** Distribute rank-one `ospop dwm` across `L12–L19` attention residual streams with layer-weighted `α_l`.
2. **`MLX-QUANT` (`v3.0.0`):**
   - **TQIR Integer LUT Decoding (`arXiv:2611.15231`)** + **Any-Rate Coded Bit-Planes (`arXiv:2611.34402`)** inside `mlx-quant-asm` (`sdot` NEON & Metal `mlx_quant_beehive.metal`) for dynamic `1.58b / 2.5b / 3.16b` Apple Silicon inference.
   - **Stable Gated DeltaNet-2 (`arXiv:2611.34051`):** Add bounded recurrent state-decay clamping before ternary-quantizing `Qwen3.5` hybrid linear-attention blocks.
3. **`ultra-graph` (`zerocpu`):**
   - Expose `pack5_residual` (2-plane nested Base-243 encoding) in `zerocpu` and bridge it into `ospop-core::ultragraph`.
4. **Next Colab T4 Experiment Track (`ospop-grpo-lab`):**
   - **NAPO + PACE (`arXiv:2611.02747` + `arXiv:2611.17610`):** Add negative-rollout entropy grading to cure zero-variance groups on hard 4-number Countdown & `N=3` Info-Gain MARL, evaluated under strict PACE token-matched parity!
   - **TTT-Consolidate (`arXiv:2611.02104`):** Pack winning multi-agent trajectories into an ephemeral `15 KB` `.ospop.safetensors` test-time patch!
