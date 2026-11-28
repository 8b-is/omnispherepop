<p align="center">
  <img src="assets/hero.svg" alt="Omnispherepop — weight programming for humans and agents" width="100%">
</p>

# Omnispherepop

[![ci](https://github.com/8b-is/omnispherepop/actions/workflows/ci.yml/badge.svg)](https://github.com/8b-is/omnispherepop/actions/workflows/ci.yml)
[![pages](https://github.com/8b-is/omnispherepop/actions/workflows/pages.yml/badge.svg)](https://github.com/8b-is/omnispherepop/actions/workflows/pages.yml)

**Weight programming for humans and agents.** Omnispherepop treats neural weights as a
program instead of an opaque blob: 1.58-bit ternary quantization, 1D/2D Walsh-Hadamard
pre-rotation, portable `.ospop.safetensors` delta patches, ultra-graphs, reversible diffs,
and an academy that teaches by making you move real weights.

## ELI5: What is Weight Programming?

Imagine a neural network as a mixing console with a billion dimmer switches (floating-point weights). Normally, you treat that console as a sealed black box: you either retrain the whole thing or ship a multi-gigabyte binary blob.

**Weight programming opens the box and treats weights like source code:**
- **Dimmer switches → 3-way light switches (`{-1, 0, +1}`):** Instead of 32-bit floats, each weight becomes off, negative, or positive (`5 trits per byte` = **1.6 bits/weight**, 95% smaller than FP32 / 88.4% smaller than FP16).
- **Smooth the spikes first (Walsh-Hadamard `--hadamard` / `--hadamard-2d`):** Before snapping weights to trits, an exact self-inverse rotation spreads rare giant outlier weights evenly across each group so normal weights don't get crushed.
- **Git diffs for fine-tuning (`trit-diff`, `pack-delta`, `apply-delta`):** Instead of shipping a whole new fine-tuned model, compress *only* what reinforcement learning changed (`ΔW`) into a portable `.ospop.safetensors` 1.58-bit patch you can inspect, stack, and reverse with a receipt.

```text
tensor layer14.o_proj.base (ternary): 65536 values in 512 groups
trits: 16384 bytes vs 262144 float bytes (93.8% smaller, 95.0% with 5-trit packing)
sparsity 42.0%  mse 0.0001  scale range [0.0178, 0.0290]  hadamard(2d) ok=true

trit-diff layer14.o_proj.base -> layer14.o_proj.grpo (group 128): 144 / 65536 changed (0.220% flip, 0 direct sign flips)
1.58b delta: 13108 B (5-trit) vs 262144 B (f32)  delta_sparsity 41.9%  delta_mse 8.439e-10  energy_retained 81.8%
```

No account, no telemetry, no model download required to start. The demo snapshot is generated deterministically, so the terminal, the browser, and CI all see the same numbers.

## 30-second tour

```bash
cargo install --git https://github.com/8b-is/omnispherepop --bin ospop

ospop inspect                                  # snapshot identity and tensors
ospop quantize --group-size 128                # ternary PTQ, real size and error numbers
ospop quantize --group-size 128 --hadamard     # 1D Walsh-Hadamard pre-rotation (W H)
ospop lens --view ternary --eli5               # the same tensor through the ternary lens
ospop learn wp.ternary                         # a lesson with an observed checkpoint

# Real safetensors checkpoints: 2D Hadamard, RLVR trit-diff, and portable 1.58b delta files
ospop --file examples/tiny-gpt2.safetensors inspect
ospop --file model.safetensors quantize --tensor layer14.o_proj.base --group-size 128 --hadamard-2d 256
ospop --file model.safetensors trit-diff --base layer14.o_proj.base --target layer14.o_proj.grpo
ospop --file model.safetensors pack-delta --base layer14.o_proj.base --target layer14.o_proj.grpo --out grpo.ospop.safetensors
ospop --file model.safetensors apply-delta --tensor layer14.o_proj.base --patch grpo.ospop.safetensors
```

## Weight programming, concretely

| Operation | What it does | Evidence |
|---|---|---|
| `quantize` | Δ-threshold or A6P `qdelta` to `{-1, 0, +1}`, optional `--hadamard` (1D) / `--hadamard-2d` (2D) | sparsity, 4/5-trit packed bytes, MSE, `hadamard_orthogonal_ok` |
| `trit-diff` | compare base vs fine-tuned/RLVR tensors through the ternary lens | `flip_rate`, `sign_flips`, 1.58b `delta_mse`, `delta_energy_retained` |
| `pack-delta` / `apply-delta` | serialize & stack portable `.ospop.safetensors` 5-trit RLVR diffs (`ospop.delta.pack5.v1`) | `artifact_bytes`, `compression_vs_fp16`, `round_trip_ok: true` |
| `lens` | one tensor through ternary, heatmap, graph, diff, histogram views | rendered output, round-trip flag |
| `diff` | reversible edit set bound to a snapshot identity | `round_trip_ok: true` |
| `prune` | keep the subgraph reachable from a root ultra-edge | kept/dropped counts, restore check |
| `learn` | 17 lessons in 5 tracks, each with an observed checkpoint | per-lesson verdict from the real runtime |
| `load --file` | read a safetensors checkpoint (dense F32/F16/BF16) | tensor count, snapshot id, strict rejection of malformed files |

Two calibrations ship. `--scheme ternary` thresholds each group at Δ = 0.7·mean|w| and keeps a per-group scale. `--scheme qdelta` applies the ultra-graph A6P rule in Q16.16, which needs no look at the data. Both report the same fields, so you can compare them on one tensor.

Every surface is one `Program` enum plus `Runtime::execute`. The CLI, the MCP server, and the browser kernel are adapters over the same operations, and `scripts/check-parity.mjs` fails the build if the browser drifts from Rust.

## Empirical highlights (`Qwen/Qwen2.5-1.5B-Instruct`, Colab T4)

Full reproducible measurements live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md):

- **1.58-bit ternary RLVR diffs outperform dense FP16 Dr. GRPO:** On 48 held-out verifiable Countdown tasks, `FP16 Base + ospop(ΔW)` scored **`25.0%`** (`37.5%` 3-num, `12.5%` zero-shot 4-num, `100%` format) vs **`20.8%`** for unquantized FP16 Dr. GRPO and `12.5%` for FP16 Base, while shrinking the diff by **88.4% vs FP16 (95.0% vs FP32)** (`303 MB` vs `2.62 GB`) and retaining `81.8%` of update energy (naturally denoising low-magnitude RLVR gradient noise).
- **Walsh-Hadamard pre-rotation cuts PTQ KL by up to 13×:** 1D `W H` dropped `k=8/28` hybrid KL from `2.59 → 0.20` (`83.3%` zero-shot format vs `0.0%` plain); 2D `H W H` dropped full `28/28` (100% 1.6-bpw) KL by **−40.6%** (`11.76 → 6.98`).
- **RLVR trit-flip anatomy:** Only `0.115%` of trits flipped across 1.31B weights (`0.00000%` direct `+1 ↔ -1` sign flips), concentrated 2.7× more heavily in attention (`k/q/o_proj`) than `down_proj`, overlapping the exact mid-network hub (`L12–L14`) with peak quantization sensitivity.

## Agents (`ospop-mcp`)

`ospop-mcp` speaks MCP over stdio with **11 tools**, so an assistant can drive the same operations you type:

```bash
printf '%s\n' \
 '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
 '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ospop_quantize","arguments":{"tensor":"layer.weight","hadamard":true}}}' \
 | ospop-mcp
```

Tool names: `ospop_load_demo`, `ospop_load_safetensors`, `ospop_inspect`, `ospop_quantize`, `ospop_trit_diff`, `ospop_pack_delta`, `ospop_lens`, `ospop_prune`, `ospop_diff`, `ospop_explain`, `ospop_learn`.

## Academy & Site

Seventeen lessons across Foundations, Deep Learning, LLMs, Weight Programming, and AI Systems. Each lesson binds a lab to a real tensor slice and verifies an observed checkpoint — sparsity, reconstruction error, patch round-trip, or graph reachability — not a multiple-choice quiz. `ospop learn` lists them; `ospop learn <id>` runs one.

`site/` is static HTML, CSS, and vanilla JS generated from the CLI by `scripts/build-site.sh`:

```bash
bash scripts/build-site.sh
python3 -m http.server 8099 --directory site   # then open http://localhost:8099/
```

## Ultra-graph & Real Checkpoint

`third_party/ultra-graph` is a submodule whose `zerocpu` crate supplies 5-trit packing (`1.6 bpw`) and the A6P Q16.16 quantizer behind `--scheme qdelta`. `examples/tiny-gpt2.safetensors` (64 tensors, ~454 KB) is committed under test for real safetensors IO verification.

## Coding agents

- `AGENTS.md` — the rules an agent must follow in this repository.
- `llms.txt` — a compact map of what exists and what does not.
- `docs/BENCHMARKS.md` — real Colab T4 `Qwen2.5-1.5B-Instruct` measurements & Rust CLI verification.
- `docs/adr/` — why one operation set, and why ultra-graph is a submodule.
- `agent-plugin/` — plugin manifest, MCP wiring, and skills.

## Repository layout

```text
crates/ospop-core       trits, PTQ, 1D/2D Walsh-Hadamard, .ospop.safetensors deltas, ultra-graphs, snapshots
crates/ospop-runtime    Program enum and Runtime::execute
crates/ospop-academy    curriculum, lessons, checkpoint verification
crates/ospop-cli        binary `ospop`
crates/ospop-mcp        binary `ospop-mcp`, 11-tool MCP over stdio
third_party/ultra-graph git submodule: zerocpu kernels (5-trit packing, A6P)
agent-plugin/           plugin manifest, MCP wiring, agent skills
examples/               real safetensors checkpoint used by tests
site/                   landing, sandbox, academy pages
scripts/                site build, owner drift check, kernel parity check
docs/                   architecture, benchmarks, roadmap, release status
```

## Publishing

Three homes, because ownership is joint. **Codeberg is canonical** (`codeberg.org/8b-is/omnispherepop`); GitHub carries two mirrors for reach, one per owner account.

| Host | Repository | Role |
|---|---|---|
| Codeberg | https://codeberg.org/8b-is/omnispherepop | canonical, receives tags first |
| GitHub | https://github.com/8b-is/omnispherepop | mirror |
| GitHub | https://github.com/peterlodri-sec/omnispherepop | mirror |

```bash
bash scripts/setup-remotes.sh --with-codeberg   # wire origin (canonical), 8b-is, peter
git push -u origin main --tags                  # canonical first
git push 8b-is main --tags
git push peter main --tags
```

`scripts/sync-owners.sh --check` fails if a URL drifts or a mirror is dropped from this table or from `OWNERS.toml`.

## Governance, Status, Contributing & License

Built with [8b.is](https://8b.is) and [Standard Galactic](https://github.com/standardgalactic). See [`GOVERNANCE.md`](GOVERNANCE.md), [`TRADEMARK.md`](TRADEMARK.md), [`CLA.md`](CLA.md), [`docs/STATUS.md`](docs/STATUS.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), and [`SECURITY.md`](SECURITY.md). Licensed **MIT OR Apache-2.0**.
