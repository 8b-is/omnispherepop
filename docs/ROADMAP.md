# Roadmap

Ordered by dependency, not enthusiasm. Each tier lists what must be true before the
tier above it starts.

## Now (implemented in this repository)

- Ternary codec with tail-padding and reserved-code validation
- PTQ with per-group scales, sparsity, and reconstruction error
- Ultra-graph with set-to-set edges and fixed-point reachability
- Immutable content-addressed snapshots with reversible patches
- `Program`/`Runtime::execute` with CLI and MCP adapters over it
- 17 lessons with observed checkpoints
- Static site generated from the CLI, with a browser reference kernel checked against Rust

## Now (second tier, landed)

- safetensors reader for dense F32/F16/BF16 with strict rejection of unsupported
  dtypes, overlapping ranges, and non-finite payloads
- 5-trit packing and the A6P quantizer via the `ultra-graph` submodule
- A committed real checkpoint (`examples/tiny-gpt2.safetensors`) under test

## Now (third tier, landed in v1.1.0)

- Orthonormal block-wise Walsh-Hadamard pre-rotation (`--hadamard` 1D `W H` and `--hadamard-2d` 2D `H_L W H_R`) in `ospop-core` with verified orthogonal MSE parity
- `ospop trit-diff` + `ospop_trit_diff` (MCP tool #10): RLVR / fine-tuning trit-flip anatomy (`0 <-> ±1`, `+1 <-> -1`) plus 1.58-bit ternary delta patching (`W_base + ospop(ΔW)`) and energy retention
- Empirical `Qwen/Qwen2.5-1.5B-Instruct` Colab T4 benchmarks in `docs/BENCHMARKS.md` (13× KL reduction at `k=8/28` with 1D Hadamard, −40.6% KL at `28/28` with 2D Hadamard, and 1.58-bit `ospop` ternary RLVR diffs outperforming dense FP16 Dr. GRPO: `25.0%` vs `20.8%`)

## Next tracks — model file IO & empirically driven weight programming

- **Track 1 — Portable 1.58-bit `.ospop.safetensors` delta writer:** serialize 5-trit packed RLVR diffs + FP32 group scales so a 303 MB 1.58-bit reasoning patch (`W_base + ospop(ΔW)`) can be applied directly at inference time
- **Track 2 — Activation-aware SmoothQuant + Hadamard fusion:** combine per-channel activation scaling with `W H` to push full 28/28 zero-shot 1.6-bpw PTQ past the accuracy cliff without recovery training
- **Track 3 — FP16-warm-started STE Ternary-Aware RLVR:** initialize STE from FP16 Binary-GRPO (`20.8%`) instead of cold-starting from zero-shot ternary (eliminating the greedy format drift observed in Run 2)
- **Track 4 — Sensitivity-gated hybrid + contrastive residual steering:** pair `L12–L14` sensitivity protection + `had1` (`k=8/28`) with `L22` contrastive reasoning steering vectors
- safetensors *writer* with quantized sidecar scales, GGUF reader for a validated subset, and hash-verified chunk storage behind the snapshot format

## Then — surfaces

- `ospop-acp`: agent-to-agent task envelopes over the same runtime, capability manifest
- WASM build of the core, so the site runs Rust instead of the JS reference kernel
- PyO3 bindings and a thin Python package: `ospop.explain`, `ospop.learn`, `ospop.lens`
- Studio (desktop) shell over the same web academy, packaged for Windows, macOS, Linux

## Later — algebra

- `merge` (three-way, rejecting overlapping unequal edits) and `graft`/`overlay`
- Memnet overlay engine: ordered delta overlays with atomic generation swaps
- Ontological Code: schemas bound to weight partitions with mechanically checkable
  predicates
- Adaptive curriculum paths, certificates, additional lessons

## Explicitly not planned

- Model training. Omnispherepop programs weights; it does not produce them.
- A universal "verified safe" claim for ontology predicates: they check structure, not
  meaning.
- Hosted cloud or public API before the governance and signing questions in
  `GOVERNANCE.md` are settled.