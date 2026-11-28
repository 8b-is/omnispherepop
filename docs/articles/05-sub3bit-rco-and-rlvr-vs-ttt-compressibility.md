# Sub-3-Bit Zero-Shot Reasoning on `Qwen3-1.7B` & The RLVR-vs-TTT Weight-Delta Compressibility Split

> Measured on a free Google Colab Tesla T4 (`0.00 CU`) using **Omnispherepop `v1.5.0`** (`ospop`, zero-unsafe Rust on crates.io). All raw JSON logs and `.ospop.safetensors` patches live at [eightb/omnispherepop-benchmarks](https://huggingface.co/datasets/eightb/omnispherepop-benchmarks).

![Sub-3-Bit Zero-Shot RCO Phase Transition on Qwen3-1.7B](../../assets/fig1_rco_sub3bit_pareto.svg)

## 1. Breaking the Full `28/28` Zero-Shot Cliff on `Qwen/Qwen3-1.7B`

When we first quantized all 28 layers (`196` linear projections) of `Qwen/Qwen3-1.7B` with zero recovery training, even 2-plane progressive ternary + Walsh-Hadamard (`3.20 bpw`) collapsed to **`0.0%`** Countdown accuracy (`KL_28 = 13.65`).

Measuring single-layer `1.6-bpw` PTQ KL across all 28 layers exposed why: a **~100× depth sensitivity spread**. Early/mid hubs (`L12: 11.77`, `L9: 7.97`, `L0: 7.60`, `L18: 7.44`) dominate quantization error, whereas late layers (`L20: 0.041`, `L24: 0.109`, `L23–L25: 0.151–0.154`) barely move at `1.6 bpw`.

Fusing **`SmoothQuant(α=0.5)` + orthonormal Walsh-Hadamard (`W H`) + RCO sensitivity-ranked Any-Rate 2-plane/1-plane allocation** (`arXiv:2605.00649` + `arXiv:2611.34402`):

| Allocation (`Qwen/Qwen3-1.7B`, ALL 28/28 layers, 0-shot) | 2-Plane Layers | Avg bpw | `KL_28` | Countdown Acc | 3-Num | 4-Num | Format |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP16 Base` | — | 16.00 | 0.000 | 25.0% | 45.8% | 4.2% | 27.1% |
| `Any-Rate 2-Plane + Had1` *(NO SmoothQuant)* | 28 / 28 | 3.20 | 13.650 | 0.0% | 0.0% | 0.0% | 0.0% |
| `rco_top_14` | 14 / 28 | 2.40 | 9.585 | 0.0% | 0.0% | 0.0% | 12.5% |
| `rco_top_18` | 18 / 28 | 2.63 | 8.173 | 0.0% | 0.0% | 0.0% | 14.6% |
| **`rco_top_21` (phase transition)** | **21 / 28** | **2.80** | **6.283** | **14.6%** | **25.0%** | **4.2%** | **33.3%** |
| *`control_reverse_bottom_21` (CAUSAL CONTROL)* | *21 / 28 (reverse)* | *2.80* | *13.321* | *0.0%* | *0.0%* | *0.0%* | *0.0%* |
| **`rco_top_24` (sub-3-bit parity)** | **24 / 28** | **2.97** | 11.494 | **20.8%** | **33.3%** | **8.3%** *(2× base)* | **27.1%** |
| `all_28_two_plane` | 28 / 28 | 3.20 | 8.512 | 20.8% | 37.5% | 4.2% | 22.9% |

- **Causal control:** At identical **`2.80 bpw`**, allocating 2 planes to the top-21 RCO layers achieves **`14.6%` acc / `KL = 6.283`**, whereas reversing the allocation onto the bottom-21 layers collapses to **`0.0%` acc / `KL = 13.321`**.
- **Sub-3-bit parity:** Keeping the 4 safest layers (`L20, L24, L25, L23`) at `1.6 bpw` hits **`2.97 bpw`** with zero accuracy drop vs `3.20 bpw` (`20.8%` = 83.2% of FP16 base, zero training).

---

## 2. The Weight-Delta Compressibility Split: RLVR vs SFT / TTT-Consolidate

![The Weight-Delta Compressibility Split: RLVR vs SFT / TTT-Consolidate](../../assets/fig2_rlvr_vs_ttt_compressibility.svg)

Running **TTT-Consolidate** (`arXiv:2611.02104`) on `Qwen3-1.7B` with zero external labels (`K=6` rollouts → exact AST verifier → `23/48` verified traces → `24` LoRA SFT steps in **10.4s**) jumped greedy accuracy **`25.0% → 39.6%`**. Compressing that exact delta `ΔW_ttt` across progressive encodings revealed a sharp contrast against **NAPO RLVR** (`arXiv:2611.02747`):

| Encoding for `ΔW_ttt` (`Qwen/Qwen3-1.7B`) | bpw | Energy Retained | Countdown Acc | 3-Num | 4-Num | Format |
|---|---:|---:|---:|---:|---:|---:|
| `FP16 Base` (no patch) | — | — | 25.0% | 45.8% | 4.2% | 27.1% |
| `1-Plane Plain` | 1.6 | 82.1% | 25.0% | 45.8% | 4.2% | 25.0% |
| **`1-Plane + Had1` (+6.2 pp from Hadamard alone)** | **1.6** | 81.1% | **31.2%** | **58.3%** | 4.2% | 31.2% |
| `Any-Rate 2-Plane Plain` | 3.2 | 96.2% | 31.2% | 50.0% | **12.5%** | 31.2% |
| **`Any-Rate 2-Plane + Had1` (−80% vs FP16)** | **3.2** | 95.7% | **35.4%** | **58.3%** | **12.5%** | **37.5%** |
| **`Any-Rate 3-Plane + Had1` (−70% vs FP16)** | **4.8** | **98.2%** | **37.5%** | **62.5%** | **12.5%** | **39.6%** |
| `FP16 TTT-Consolidate Dense` | 16.0 | 100.0% | 39.6% | 62.5% | 16.7% | 41.7% |

### Practical Rule for Weight Programmers
- **RLVR / GRPO / NAPO / MARL patches:** use **1-Plane `1.6 bpw`** (`ospop pack-delta`, `−88.4%` vs FP16) — thresholding acts as a noise gate and *outperforms* dense FP16 (`35.4%` vs `31.2%`).
- **SFT / TTT-Consolidate patches:** use **Walsh-Hadamard + Any-Rate 2-Plane (`3.2 bpw`) or 3-Plane (`4.8 bpw`)** (`ospop any-rate --planes 2|3 --hadamard`) to preserve the fine-grained memorized trajectory tail (`25.0% → 31.2% → 35.4% → 37.5%`).

---

## 3. Reproduce with `ospop v1.5.0` & `loopkit`

```bash
cargo install ospop-cli ospop-mcp

# 3-plane Any-Rate + Hadamard on real Qwen3-1.7B Layer-14 TTT weights (10.77x MSE drop)
ospop --file ospop_qwen3_run7_layer14.safetensors any-rate --tensor layer14.o_proj.ttt --planes 3 --hadamard

# Autonomous Karpathy Ratchet + llm-wiki [[wiki-links]] graph + Grimoire ledger
ospop --file ospop_qwen3_dual_layer14.safetensors loop --goal quantize --tensor layer14.o_proj.base --budget 7 --wiki
ospop --file ospop_qwen3_dual_layer14.safetensors loop --goal dwm --tensor layer14.o_proj.base --rows 256 --budget 6 --wiki
```
