<p align="center">
  <img src="assets/logo.svg" alt="Omnispherepop logo" width="88" height="88" />
</p>

<h1 align="center">Omnispherepop (<code>ospop</code>)</h1>

<p align="center">
  <strong>Weight programming for humans and agents (<code>v1.16.0</code>).</strong><br />
  1.58-bit ternary PTQ · Any-Rate progressive (<code>1.6 → 4.8 bpw</code>) · Zero-float <code>p/q · 2^m</code> Rust &amp; Triton kernels · 1D/2D Walsh-Hadamard · JNSP stackable <code>.ospop.safetensors</code> diffs · Ablagent / DWMIP · LoopKit ratchet · Bare-metal <code>CORDIS ⊕ PHX ⊕ WST ⊕ USP</code> fusion · Zero-float AllenAI &amp; NVIDIA ports · Sovereign <code>ospop-sphere</code> 108-bead Q16 STE QAT, Ultra-<code>p/q</code>-MaxText/MoE + <code>CavemanKvCache</code> &amp; Pure FASM→WASM <code>1,655 B</code> Autoregressive Transformer · 14-tool MCP server · Triangle of Elders &amp; CaveCrew Swarm skills
</p>

<p align="center">
  <a href="https://github.com/8b-is/omnispherepop/stargazers"><img src="https://img.shields.io/github/stars/8b-is/omnispherepop?style=for-the-badge&logo=github&color=56e0a0" alt="GitHub Stars" /></a>
  <a href="https://crates.io/crates/ospop-cli"><img src="https://img.shields.io/crates/v/ospop-cli?style=for-the-badge&logo=rust&color=ff7a90" alt="crates.io" /></a>
  <a href="https://github.com/8b-is/omnispherepop/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/8b-is/omnispherepop/ci.yml?style=for-the-badge&label=CI" alt="CI" /></a>
  <a href="https://github.com/8b-is/omnispherepop/actions/workflows/pages.yml"><img src="https://img.shields.io/github/actions/workflow/status/8b-is/omnispherepop/pages.yml?style=for-the-badge&label=Pages" alt="Pages" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-7cc4ff?style=for-the-badge" alt="License" /></a>
  <a href="https://huggingface.co/datasets/eightb/omnispherepop-benchmarks"><img src="https://img.shields.io/badge/HF-Benchmarks%20%26%20Patches-ffcc4d?style=for-the-badge&logo=huggingface" alt="Hugging Face Benchmarks" /></a>
</p>

<p align="center">
  <a href="https://8b-is.github.io/omnispherepop/">Live Sandbox &amp; Landing Page</a> ·
  <a href="https://github.com/8b-is/kin.8b.is">kin.8b.is Lab Companion</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture Manual</a> ·
  <a href="skills/triangle-of-elders/SKILL.md">Triangle of Elders Skill</a> ·
  <a href="skills/sota-evolve-caveman-swarm/SKILL.md">CaveCrew Swarm Skill</a> ·
  <a href="#install">One-Line Install</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a>
</p>

<p align="center">
  <img src="assets/hero.svg" alt="Omnispherepop — weight programming for humans and agents" width="100%">
</p>

---

## ELI5: What is Weight Programming?

Imagine an LLM as a mixing console with **1.5 billion dimmer switches** (floating-point weights). Normally, you treat that console as a sealed black box: retrain everything or ship a multi-gigabyte binary blob.

**Omnispherepop opens the box and treats neural weights like source code:**

- **Dimmer switches → 3-way switches (`{-1, 0, +1}`):** Compress weights to **5 trits per byte (1.6 bits/weight)** — **95.0% smaller than FP32 / 88.4% smaller than FP16** with zero `unsafe` Rust.
- **Smooth outlier spikes first (`--hadamard` / `--hadamard-2d`):** An exact self-inverse Walsh-Hadamard rotation spreads giant outlier channels evenly across each 128-weight group before snapping to trits (cutting PTQ KL by **up to 13×**, and **4.0× full-model** when fused with SmoothQuant).
- **Git diffs for fine-tuning, RLVR & MARL (`trit-diff`, `pack-delta`, `apply-delta`):** Compress *only* what RL changed (`ΔW`) into a portable `.ospop.safetensors` 1.58-bit patch you can inspect, stack orthogonally across skills, and reverse with a receipt.
- **Evidence-first directional surgery (`ospop dwm` — wired with [Ablagent / DWMIP](https://github.com/Blackfrost-AI/Ablagent)):** Project out a single unit direction (`W' = W - α d̂ (d̂ᵀ W)`) with independent replay verification, fail-closed policy gates (`--strict-gate`), and 1.58-bit patch export.
- **Autonomous Ratchet Loops & Compounding Experiment Graph (`ospop loop` — `loopkit`):** Combines Karpathy's `autoresearch` ratchet (`KEEP`/`REVERT` + plateau exit) with Karpathy's `llm-wiki` `[[wiki-links]]` Markdown knowledge graph and [`llm-belie-fs`](https://github.com/8b-is/llm-belie-fs) append-only Grimoire receipts so future runs never repeat dead-ends.

```text
trit-diff layer14.o_proj.base -> layer14.o_proj.s3_marl (group 128): 57 / 65536 changed (0.087% flip, 0 direct sign flips)
pack-delta (ospop.delta.pack5.v1): 15478 B vs 262144 B f32 (94.1% smaller vs f32, 88.2% vs fp16)  energy_retained 82.3%  round_trip true
apply-delta layer14.o_proj.base: stacked 2 patch(es) [math + s3_marl] (30956 B total)  ok=true

dwm layer.weight [16x32] (dense.rank_one_output.v0, alpha=0.60): attenuation 60.0% (1.58b patch 45.8%)  rel_frob 0.232  replay_ok=true
gate=eligible  authorization=not_granted  trit_flip=9.375% (sign_flips=0)  1.58b_patch=408 B  round_trip=true
```

No account, no telemetry, no model download required to start. The demo snapshot is generated deterministically so your terminal, browser sandbox, MCP agent, and CI see the exact same numbers.

---

## Install

### One-liner (macOS & Linux)
```bash
curl -fsSL https://raw.githubusercontent.com/8b-is/omnispherepop/main/scripts/install.sh | sh
```

### Cargo (crates.io — Rust 1.78+)
```bash
cargo install ospop-cli ospop-mcp
```

### Homebrew (macOS & Linux)
```bash
brew install --formula https://raw.githubusercontent.com/8b-is/omnispherepop/main/packaging/homebrew/ospop.rb
```

### Agent Skill (`npx skills`) & MCP Server
```bash
# Install the Omnispherepop skill for Claude Code, OpenCode, Codex, Cursor, etc.
npx skills add 8b-is/omnispherepop
```
```json
{
  "mcpServers": {
    "omnispherepop": {
      "command": "ospop-mcp",
      "args": []
    }
  }
}
```

---

## 30-Second Tour

```bash
ospop inspect                                         # content-addressed snapshot identity
ospop quantize --group-size 128 --hadamard --eli5     # 1.58b ternary PTQ + 1D Walsh-Hadamard
ospop any-rate --planes 3 --hadamard --eli5           # Any-Rate progressive 1.6 -> 4.8 bpw in ONE file
ospop dwm --tensor layer.weight --alpha 0.6 --eli5    # Ablagent/DWMIP rank-1 directional edit
ospop loop --goal quantize --wiki --eli5              # LoopKit ratchet + llm-wiki [[wiki-link]] graph
ospop lens --view ternary --eli5                      # inspect trits visually
ospop learn wp.ternary                                # interactive lab with observed checkpoint

# Real safetensors checkpoints: 2D Hadamard, RLVR/MARL trit-diff, and multi-skill 1.58b stacking
ospop --file examples/tiny-gpt2.safetensors inspect
ospop --file ckpt.safetensors quantize --tensor layer14.o_proj.base --group-size 128 --hadamard-2d 256
ospop --file ckpt.safetensors trit-diff --base layer14.o_proj.base --target layer14.o_proj.grpo
ospop --file ckpt.safetensors pack-delta --base layer14.o_proj.base --target layer14.o_proj.grpo --out math.ospop.safetensors
ospop --file ckpt.safetensors apply-delta --tensor layer14.o_proj.base --patch math.ospop.safetensors --patch marl.ospop.safetensors
```

---

## Architecture: Harness → Loop → Graph

Reliable AI weight engineering isn't a better prompt — it's three distinct layers (read our full guide: [`docs/articles/02-harness-loop-graph-for-weight-engineering.md`](docs/articles/02-harness-loop-graph-for-weight-engineering.md)):

| Layer | Role | Inside Omnispherepop |
|---|---|---|
| **Harness** *(Environment & Walls)* | Gives humans & agents narrow tools, memory on disk, and unbypassable guardrails | One `Program` enum across CLI, **14-tool `ospop-mcp`**, and browser; `#![forbid(unsafe_code)]` zero-dependency `ospop-core`; `AGENTS.md` + `llms.txt` |
| **Loop** *(Evidence, Not Vibes)* | Replaces self-report with deterministic checks, replay receipts, and hard exits | `round_trip_ok`, `hadamard_orthogonal_ok`, `replay_ok`, Rust↔JS `check-parity.mjs`, and fail-closed `ospop dwm --strict-gate` (exit `2`) |
| **Graph** *(Composable Flow)* | Splits independent work into frozen, reversible, stackable artifacts | Ultra-graph set-to-set edges (`ospop_core::graph`) and orthogonal 1.58-bit `.ospop.safetensors` multi-skill patch stacking |

---

## Directional Weight Modification (Ablagent / DWMIP)

Omnispherepop natively integrates the evidence-first **DWMIP** contract pioneered by [`Blackfrost-AI/Ablagent`](https://github.com/Blackfrost-AI/Ablagent) (Apache-2.0) in zero-unsafe Rust (`crates/ospop-core/src/dwm.rs`, `ospop dwm`, `ospop_dwm`):

- **Exact rank-one projection:** `W' = W - α d̂ (d̂ᵀ W)` (`dense.rank_one_output.v0`) or input-space `W' = W - α (W d̂) d̂ᵀ`, computed in FP64 accumulation with strict unit-norm binding (`dwmip.bound-direction.v0`).
- **Independent replay & fail-closed gate:** Every run replays the transform, checks perturbation bounds (`rel_frobenius_delta`), audits trit flips, and with `--strict-gate` exits `2` (`status: "blocked"`, `authorization: "not_granted"`) whenever external behavioral redline evidence is absent.
- **1.58-bit DWM patch bridge:** Export any directional intervention directly to `.ospop.safetensors` (`--out dwm.ospop.safetensors`) and stack it alongside RLVR or MARL skill patches!

---

## Operations & 14 MCP Tools

| CLI Operation | MCP Tool | What it does | Measured Evidence |
|---|---|---|---|
| `inspect` | `ospop_inspect` | snapshot identity & tensor shapes | SHA-256 snapshot id, tensor count |
| `quantize` | `ospop_quantize` | `ternary` or A6P `qdelta`, optional `--hadamard` / `--hadamard-2d` | sparsity, 4/5-trit bytes, MSE, `hadamard_orthogonal_ok` |
| `any-rate` | `ospop_any_rate` | Any-Rate progressive residual ternary (`arXiv:2611.34402`, 1..4 planes in ONE file) | progressive `curve` (bpw, MSE, RMSE), `mse_improvement_x`, `round_trip_ok` |
| `trit-diff` | `ospop_trit_diff` | compare base vs RLVR/MARL weights through the ternary lens | `flip_rate`, `sign_flips`, `delta_mse`, `delta_energy_retained` |
| `pack-delta` / `apply-delta` | `ospop_pack_delta` | serialize & stack `.ospop.safetensors`, optional `--jnsp` (`arXiv:2611.17103`) | `artifact_bytes`, `compression_vs_fp16`, `jnsp.order_invariant`, `round_trip_ok` |
| `dwm` | `ospop_dwm` | Ablagent/DWMIP rank-1 directional edit + deployed-precision audit (`arXiv:2611.00665`) | `directional_attenuation`, `deployed_precision_drift`, `replay_ok`, `decision` |
| `loop` | `ospop_loop` | LoopKit Karpathy ratchet (`KEEP`/`REVERT`) + `llm-wiki` `[[wiki-link]]` DAG | frozen dead-end ledger, plateau exit, Grimoire JSON receipt |
| `lens` | `ospop_lens` | ternary, heatmap, graph, diff, sparsity-histogram views | rendered output, round-trip flag |
| `diff` / `prune` | `ospop_diff` / `ospop_prune` | reversible snapshot edit / ultra-graph reachability | `round_trip_ok`, kept/dropped counts |
| `learn` / `explain` | `ospop_learn` / `ospop_explain` | 17 observed-checkpoint labs & ELI5 explainer | per-lesson runtime checkpoint verdict |
| `--file` / `load` | `ospop_load_safetensors` / `ospop_load_demo` | dense F32/F16/BF16 safetensors loader | strict rejection of malformed files |

### DyadLang Verification & Causal Graph (`docs/dyad/`)

Continuous `ModelingToolkit` verification (`OmnispherepopRCOAnyRate`) of `2.80 bpw` RCO phase transition (`trit_gate` separation vs reverse causal control), SmoothQuant+Hadamard `4.0x` KL decay, Any-Rate 3-plane MSE convergence, and `Q16.16` parity lives in [`docs/dyad/omnispherepop_rco_anyrate.dyad`](docs/dyad/omnispherepop_rco_anyrate.dyad) and [`docs/dyad/verification_receipt.json`](docs/dyad/verification_receipt.json).

<p align="center">
  <img src="docs/dyad/omnispherepop_rco_graph.svg" alt="Omnispherepop RCO + Any-Rate Dyad Causal Graph" width="860">
</p>

---

## Empirical Highlights (Free Colab T4 · Verified Against Rust CLI)

Full reproducible numbers live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and public artifacts/patches on Hugging Face at https://huggingface.co/datasets/eightb/omnispherepop-benchmarks:

- **Live `0.00 pp` zero-interference dual-skill stacking (`Qwen/Qwen3-1.7B`):** Stacking `Δ_math_1.58b + Δ_marl_1.58b` simultaneously onto one base reproduced exact single-patch Countdown Math (**`33.3%`**, 4× zero-shot 4-num transfer `4.2% → 16.7%`) AND exact `s3-maze` swarm solve (**`50.0%`** at `N=4` & `N=6`, `8.0` steps) — backed by **`global cos = -0.00001`** across all 28 layers (`196` matrices), and verified triple-stacking `[Math RLVR + InfoGain MARL + Ablagent DWM]` in Rust `ospop v1.3.0` (`46,434 B` total vs `262,144 B` f32).
- **1.58-bit Math RLVR diffs beat dense FP16 Dr. GRPO (`Qwen2.5-1.5B`):** On 48 held-out Countdown tasks, `FP16 Base + ospop(ΔW)` hit **`25.0%`** (`100%` format, **−88.4% vs FP16**) vs **`20.8%`** for full FP16 Dr. GRPO and `12.5%` for FP16 Base.
- **1.58-bit `s³` Cooperative MARL diffs beat dense FP16 MARL (`HuggingFaceSwarms/s3-maze`):** Trained only on `N=2` swarms (`6.5 min` on T4), `FP16 Base + ospop 1.58b MARL Diff` reached **`100.0%` solve** (`5.2` steps, `44.3%` redundancy, `+1.520` reward) at `N=4` (beating FP16 MARL `95.8%`) and **`100.0%`** at `N=6` (3× team-size scaling!).
- **Math RLVR and Cooperative MARL are near-exact orthogonal:** Peak trit-flip bands separate by depth (`L12–L14` vs `L14–L19`), and even on shared Layer 14 `cos(ΔW_math, ΔW_marl) = -0.00015` (`o_proj`) / `+0.00038` (`down_proj`).
- **SmoothQuant + Walsh-Hadamard fusion (`SQ(α=0.5) + had1`):** Cuts full `28/28` zero-shot 1.6-bpw PTQ KL **4.0×** (`11.76 → 2.94`).
- **Live MLX-QUANT-LORA-OmnispherePop + PHX v1.4.0 + FieldScan (`Qwen3.5-4B-MLX-4bit`, M1 Max `4.04 GB` VRAM):** Published at https://huggingface.co/eightb/qwen35-4b-ospop-phx-fieldscan-v1.4. All 8 adapted Layer-31 + `pre_head` `ΔW` matrices packed via `ospop pack-delta --group-size 128 --hadamard` into **`26.37 MB` vs `456.13 MB` FP32 (`17.30×` smaller, `8/8 round_trip_ok: true`)**, where **`1.60 bpw` 1-plane OmnispherePop beat full BF16 QLoRA** on both validation perplexity (**`3.420` vs `3.527`**, `-4.36×` vs `14.904` base) and held-out accuracy (**`3/10` vs `2/10`**) by denoising overfitting residuals.

---

## Bare-Metal `CORDIS ⊕ PHX ⊕ WST ⊕ USP` Fusion & AllenAI/NVIDIA Ports (`v1.9.0–v1.10.0`)

Omnispherepop extends its zero-unsafe CPU core into a **`#![no_std]` · `#![forbid(unsafe_code)]` · `FP_OPS = 0`** bare-metal substrate verified on both **`aarch64-unknown-none`** and **`x86_64-unknown-none`**:

- **`cordis-core`** ([`crates/cordis-core`](crates/cordis-core)): Zero-unsafe scoped `Context` tree (`root`/`isolate`), `Fiber` lifecycle (`Pending → Loading → Active → Unloading → Disposed / Failed`), LIFO reversible `Disposer` rollback, reactive `inject` convergence, and `888 B` `FP_OPS = 0` FASM boot stub ([`boot.fasm`](crates/cordis-core/fasm/boot.fasm) + [`linker.ld`](crates/cordis-core/fasm/linker.ld)).
- **`phx-usp`** ([`crates/phx-usp`](crates/phx-usp)): Single-source `ternary_gemm`, `hadamard_block_i32`, and `dwm_project_q16`, 64-byte `PhxDispatchPacket` + `PhxThoughtFrame64` (`PRINTABLE = HELD ∧ READ`), 13-sentinel `Doorbell` (`243..=255` + `TwoHeats` SM router), and 4 `PhxDispatchable` backends proven **byte-identical (`Cpu == Apple == Amd == Nvidia`, `witness=0x2dbeac03`)**.
- **`wst-core` + `wst-hug`** ([`crates/wst-core`](crates/wst-core), [`crates/wst-hug`](crates/wst-hug)): Append-only Weight-Space-Time `UltraGraph` storing `PhxFrame64` edge receipts, `O(deg)` Edge Teleportation, and zero-float Q16 Irwin-Hall **Graph-Native Thompson Sampling (GNTS)**. Run `cargo run --release -p wst-hug --bin wst_bench`:

| Optimizer (`budget = 24`, `layer.weight`) | Best MSE | Winning Action | Executions | Edge Teleportation | Wall Time |
|---|---:|---|---:|---:|---:|
| `loopkit::run_quantize_ratchet` | `0.023985` | `any-rate-3plane-hadamard` | `7` | `0%` | `216 µs` |
| **CORDIS-WST GNTS (`FP_OPS = 0`)** | **`0.009400` (`2.55×` lower)** | `AnyRate { group_log2: 5, planes: 4, hadamard: true }` | `13` | **`11/24` (`45%`)** | `328 µs` |

- **`ospop-ports`** ([`crates/ospop-ports`](crates/ospop-ports)): Zero-float, zero-dependency bare-metal Rust ports of top **AllenAI** (`DolmaBloom`, `DatamapRing`, `OLMo-core` dropless MoE permute/unpermute & `SkipStepAdamW`, `Longformer` `O(N·W)` sliding-window Q15 attention, `Liger` `O(1)`-RAM fused-linear cross-entropy, `rustberta-snli` Kleene scorer, `AllenNLP` Q14 LSTM) and **NVIDIA** (`cutile-rs` disjoint tiles, `CUTLASS/CuTe` const-generic `CuteLayout` + XOR bank-free swizzle, `nvFuser` static fusion scheduler, `Model-Optimizer` precision tiers, `Apex` multi-tensor apply, `NCCL` integer ring all-reduce, `Megatron-Core` router replay) primitives — with 2 verified `1/1 cycle/op` capsules live on `https://g8t.is` (`ospop_cute_swizzle_offset_u64` `8b3bb6bb9f454691c8000ea7ed6aef89`, `54 B`; `ospop_dolma_bloom_probe_mask_u64` `9f7647738fd0c71d65febc4fc7227fe2`, `35 B`).
- **`ospop-sphere` (`v1.11.0`, `ospop sphere-loop`)** ([`crates/ospop-sphere`](crates/ospop-sphere)): Sovereign `#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0` MaxText/Flax → HF/OSPOP `PARAM_MAPPING` + single-pass fused stride-transposed Walsh-Hadamard ternary packer (`15.06×` smaller than FP32 on `128×256` in `410 µs`) + zero-dequantization dual-bitplane GEMV + `#![no_std]` SafeTensors & `8BQ0` wire codecs + pure-functional JAX-like `SphereMlpParams` Q16 reverse-mode autograd (`0` hot-loop allocations) + **`SphereLoop108`** (`108` beads, Ternary STE QAT + orthogonal Hadamard + exact integer Hypersphere Geodesic Projection + `SkipStepAdamW` + `CORDIS` rollback guard + 4-backend `PHX-USP` parity). Live ablation (`cargo run --release -p ospop-sphere --example sphere_108_bench`): drives quantized ternary inference MSE down to **`135`** vs **`644`** for apples-to-apples Baseline PTQ (**`4.77×` lower MSE**, `8.0 ms`, `USP witness=0xb9488335`). Backed by 2 verified `1/1 cycle/op` capsules live on `https://g8t.is`: `ospop_sphere_ste_proj_u64` (`c5e2a0a729faf7e0a64093b99fb2f102`, `54 B`) and `ospop_maxtext_transpose_idx_u64` (`11e22400d4e7616fb056cb7c2a80e10c`, `47 B`).
- **Ultra-`p/q`-MaxText (`v1.12.0`, `ospop maxtext`)** ([`crates/ospop-sphere/src/ultra_pq_maxtext.rs`](crates/ospop-sphere/src/ultra_pq_maxtext.rs)): Full zero-float (`FP_OPS = 0`, `#![no_std]`, `#![forbid(unsafe_code)]`) causal MaxText Transformer Decoder Layer (**GQA + Bhaskara Integer RoPE + Integer RMSNorm + Integer Rational SwiGLU + Piecewise-Rational `exp2` Softmax + Continued-Fraction `p/q · 2^m` Progressive 1-Plane / 2-Plane Dual-Bitplane Weights**). Live benchmark (`cargo run --release -p ospop-sphere --example ultra_pq_maxtext_bench` on Layer 14/32, `d=256`, GQA `8Q:2KV`, SwiGLU `mlp=512`, `seq=16`): **`199,552 B` packed vs `2,228,224 B` FP32 (`11.17×` smaller)**, **2-plane progressive `p/q` MSE `132` vs `573` 1-plane (`4.34×` lower)**, **`3.28 ms/tok`** zero-dequant causal forward, SafeTensors + `8BQ0` export, `PhxFrame64` Spark Contract PASS, and 4-backend `PHX-USP` parity (`witness=0x6d87a9ec`). Backed by 2 verified `1/1 cycle/op` capsules on `https://g8t.is`: `ospop_pq_maxtext_silu_q16_u64` (`305d8d27b8a439b7b0ff51c81d9a3aec`, `108 B`) and `ospop_pq_maxtext_rope_rot_u64` (`f7d8bdf0b6411b5add0932bff69f7367`, `60 B`).
- **Ultra-`p/q`-MoE + `CavemanKvCache` (`v1.13.0`, `ospop moe`)** ([`crates/ospop-sphere/src/ultra_pq_moe.rs`](crates/ospop-sphere/src/ultra_pq_moe.rs)): Sovereign zero-float (`FP_OPS = 0`, `#![no_std]`, `#![forbid(unsafe_code)]`) DeepSeek-V3/Mixtral **Sparse MoE** (`E=8` experts, `top_k=2`) fusing `ospop_ports::moe_router` dropless permutation + **2-plane `3.20 bpw` router** + **1-plane `1.60 bpw` SwiGLU experts** + **DeepSeek-V3 auxiliary-loss-free integer router bias balancing (`update_router_bias_q16`)**, paired with **`CavemanKvCache`** (1.58-bit ternary Walsh-Hadamard + `PqRationalScale` dual-bitplane KV compactor + **zero-dequantization causal attention `caveman_kv_attend_q16`**). Live benchmark (`cargo run --release -p ospop-sphere --example ultra_pq_moe_bench` on Layer 14/32, `E=8`, `top_k=2`, `d=128`, `mlp=256`, GQA `4Q:2KV`, `seq=16`): MoE weights **`227,968 B` packed vs `3,149,824 B` FP32 (`13.82×` smaller)**, **`32/128` active expert evals (`75.0%` sparse compute saved, `595 µs/tok`)**, aux-loss-free bias imbalance **`12 → 4`**, `CavemanKvCache` **`704 B` vs `8,192 B` FP32 (`11.64×` KV RAM savings, zero-dequant attn MSE `57` Q16, `2 µs/tok`)**, SafeTensors (`204,432 B`, `57` tensors) + `8BQ0` export, `PhxFrame64` Spark Contract PASS, and 4-backend `PHX-USP` parity (`Cpu == Apple == Amd == Nvidia`, `witness=0x1fef63a1`). Backed by verified `1/1 cycle/op` capsule on `https://g8t.is`: `ospop_moe_bias_balance_step_u64` (`0037ed8ef5897c492f51d2d977641352`, `74 B`). Also ships reusable [`skills/sota-evolve-caveman-swarm/`](skills/sota-evolve-caveman-swarm) CaveCrew Ultra workflow.
- **Bonsai-Obliterated-44M × Cascading CSS → Pure FASM-WASM (`v1.14.0–v1.15.0`, `ospop bonsai`)** ([`kernels/fasm-wasm/`](kernels/fasm-wasm), [`crates/ospop-sphere/src/bonsai_cascade.rs`](crates/ospop-sphere/src/bonsai_cascade.rs)): Hand-assembled WebAssembly 1.0 binaries emitted **directly by `fasm 1.73` macros** (zero C, zero LLVM, zero Rust WASM glue, **`0` float opcodes**):
  - **Micro-kernel (`bonsai_ospop.wasm`, `668 B`, `243.7×` smaller than SHADOW-50M's `159 KiB`):** `14.66M` 64-dim `ternary_dot_pq`/sec (`68 ns/call`) + `hadamard_8` + `phx_fnv1a` + CSS-specificity-cascaded circuits (`#token-245.math`, `#token-246.pq`, `#token-247.sort`, `#token-251.seal`).
  - **Full Autoregressive Transformer Engine (`bonsai_transformer.wasm`, `1,655 B`, `98.4×` smaller than SHADOW-50M):** `isqrt_i64` + `pq_rmsnorm_q16` + 2-plane `Q/K/V/O` `ternary_gemv_2p_pq` + causal `kv_attend_and_cache` + rational `pq_swiglu_q16` + `lm_head` + `argmax_i32` + CSS cascade, running live in V8 at **`2,857.2 tokens/sec` (`0.350 ms/tok`, `FP_OPS = 0`)** with **`0-diff` bit-exact 32-token autoregressive stream parity** against `#![no_std]` Rust (`state_witness=0xe79e6053`, `0x62` seal `0x629e6087`).
  - **Dual-Use `cascade.css` + Offline HTML Bundle:** The exact same stylesheet compiles the FASM circuit table via W3C CSS specificity AND styles the zero-purple offline single-file HTML autoregressive runtime ([`bonsai_ospop_singlefile.html`](kernels/fasm-wasm/bonsai_ospop_singlefile.html)). Bonsai-44M ternary footprint: **`9.76 MB` (1-plane) / `11.58 MB` (hybrid 2p-attn)** vs `168.8 MB` FP32 (`14.58×` smaller; beats SHADOW-50M's `19.8 MB`). Backed by verified `g8t.is` capsules `ospop_css_specificity_cascade_u64` (`de107599076554b1a966883eb3354549`, `35 B`) and `ospop_wasm_isqrt_rmsnorm_step_u64` (`8dd25159975ea0b7363e91bee75c7531`, `63 B`).

---

## Notebooks & Educational Articles

### Runnable Colab / Jupyter Notebooks ([`notebooks/`](notebooks/))
| Notebook | Topic | Launch |
|---|---|---|
| [`01_weight_programming_158bit_ptq.ipynb`](notebooks/01_weight_programming_158bit_ptq.ipynb) | 1.58-bit PTQ, outlier Walsh-Hadamard (`W H`), Rust CLI parity | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/8b-is/omnispherepop/blob/main/notebooks/01_weight_programming_158bit_ptq.ipynb) |
| [`02_rlvr_trit_diff_and_dual_skill_stacking.ipynb`](notebooks/02_rlvr_trit_diff_and_dual_skill_stacking.ipynb) | HF checkpoints, Math vs MARL orthogonality, `.ospop.safetensors` stacking | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/8b-is/omnispherepop/blob/main/notebooks/02_rlvr_trit_diff_and_dual_skill_stacking.ipynb) |
| [`03_dwm_abliteration_evidence_first.ipynb`](notebooks/03_dwm_abliteration_evidence_first.ipynb) | Ablagent / DWMIP rank-one surgery, `--strict-gate`, 1.58b patch export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/8b-is/omnispherepop/blob/main/notebooks/03_dwm_abliteration_evidence_first.ipynb) |

### Educational Articles ([`docs/articles/`](docs/articles/))
1. [**From Floating-Point Blobs to Weight Programming**](docs/articles/01-llm-training-and-weight-programming.md) — ELI5 → SOTA guide to LLM training, RLVR, MARL, Walsh-Hadamard, SmoothQuant, and 1.58-bit diffs.
2. [**Harness, Loop, Graph for Weight Engineering**](docs/articles/02-harness-loop-graph-for-weight-engineering.md) — Applying the 3-layer agent architecture (environment, verifiable evidence, dependency flow) to reliable weight systems.
3. [**Evidence-First Directional Weight Modification (DWM / DWMIP)**](docs/articles/03-directional-weight-modification-dwmip.md) — How Ablagent's rank-one projection and fail-closed gates bridge to stackable 1.58-bit `.ospop.safetensors` patches.
4. [**November 2026 Research Frontier → Applied Roadmap**](docs/articles/04-nov-2026-research-frontier.md) — Deep dive into JNSP (`arXiv:2611.17103`), Deployed-Precision Auditing (`arXiv:2611.00665`), Any-Rate coded bit-planes, NAPO, PACE, and TTT-Consolidate.
5. [**Sub-3-Bit RCO Pareto & RLVR-vs-TTT Compressibility**](docs/articles/05-sub3bit-rco-and-rlvr-vs-ttt-compressibility.md) — Breaking the `2.80–2.97 bpw` zero-shot PTQ cliff on `Qwen3-1.7B` and why RLVR peaks at `1.6 bpw` while TTT-Consolidate climbs monotonically across bitplanes.

---

## Repository Layout

```text
crates/ospop-core       zero-unsafe core: O(V+E) worklist graph, SWAR LUT ternary, PTQ, 1D/2D tiled Hadamard, Any-Rate, zero-float p/q*2^m (pqm), .ospop.safetensors, DWM/DWMIP, LoopKit, snapshots
crates/ospop-runtime    ultra-optimized Program enum and Runtime::execute (single truth for CLI, MCP, browser)
crates/ospop-academy    17 lessons across 5 tracks with observed checkpoints
crates/ospop-cli        binary `ospop`
crates/ospop-mcp        binary `ospop-mcp`, 14-tool MCP over stdio
crates/cordis-core      #![no_std] #![forbid(unsafe_code)] FP_OPS=0 CORDIS lifecycle kernel + FASM x86-64 boot.fasm & linker.ld
crates/phx-usp          #![no_std] #![forbid(unsafe_code)] FP_OPS=0 PHX (+) USP 64B packet, 13-sentinel Doorbell & 4 bit-identical backends
crates/wst-core         #![no_std] #![forbid(unsafe_code)] FP_OPS=0 Weight-Space-Time UltraGraph, Edge Teleportation & Q16 GNTS Thompson sampler
crates/wst-hug          CORDIS (+) PHX (+) WST (+) USP hugging plugin & live `wst_bench` binary
crates/ospop-ports      #![no_std] #![forbid(unsafe_code)] FP_OPS=0 bare-metal AllenAI & NVIDIA algorithm ports
crates/ospop-sphere     #![no_std] #![forbid(unsafe_code)] FP_OPS=0 MaxText/SafeTensors/.8bq bridge + JAX-like SphereTree Q16 autograd + 108-bead Spherical STE QAT loop
hf-kernel-ospop-pqm-triton/ Hugging Face Kernel Hub package for zero-float PQM Any-Rate 2-Plane Triton GPU kernels
kernels/triton/         zero-float-PTX p/q*2^m 1-plane & fused 2-plane Any-Rate Triton GPU kernels + 28-layer Qwen3 bench
notebooks/              3 runnable Colab / Jupyter notebooks
docs/ARCHITECTURE.md    full systems architecture reference manual (diagrams, design decisions, wire formats)
docs/articles/          educational deep-dives on LLM training, weight-programming, Harness/Loop/Graph, DWMIP, Sub-3-Bit RCO
skills/omnispherepop/   `npx skills add 8b-is/omnispherepop` agent skill
packaging/homebrew/     Homebrew formula (`ospop.rb`)
scripts/                one-liner `install.sh`, site build, owner drift check, Rust<->JS parity check
site/                   GitHub Pages landing page, live ternary sandbox, academy pages
third_party/ultra-graph git submodule: zerocpu kernels (5-trit packing, A6P)
```

---

## Star History

<a href="https://star-history.com/#8b-is/omnispherepop&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=8b-is/omnispherepop&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=8b-is/omnispherepop&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=8b-is/omnispherepop&type=Date" />
 </picture>
</a>

---

## Publishing & Mirrors

Three homes, because ownership is joint. **Codeberg is canonical** (`codeberg.org/8b-is/omnispherepop`); GitHub carries two mirrors for reach, one per owner account.

| Host | Repository | Role |
|---|---|---|
| Codeberg | https://codeberg.org/8b-is/omnispherepop | canonical, receives tags first |
| GitHub | https://github.com/8b-is/omnispherepop | mirror |
| GitHub | https://github.com/peterlodri-sec/omnispherepop | mirror |

`scripts/sync-owners.sh --check` fails CI if a URL drifts or a mirror is dropped from this table or from `OWNERS.toml`.

## Governance, Acknowledgments & License

Built with [8b.is](https://8b.is) and [Standard Galactic](https://github.com/standardgalactic). See [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md), [`GOVERNANCE.md`](GOVERNANCE.md), [`TRADEMARK.md`](TRADEMARK.md), [`CLA.md`](CLA.md), [`docs/STATUS.md`](docs/STATUS.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), and [`SECURITY.md`](SECURITY.md). Licensed **MIT OR Apache-2.0**.
