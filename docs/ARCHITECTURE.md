# Omnispherepop (`ospop`) Architecture Reference (`v1.7.0`)

> Definitive technical manual for engineers, systems architects, and AI agents working on **Omnispherepop** — a zero-unsafe Rust weight-programming platform unifying 1.58-bit ternary PTQ, Any-Rate progressive bitplanes, exact zero-float `p/q * 2^m` integer kernels, Walsh-Hadamard pre-rotation, JNSP order-independent patch stacking, evidence-first DWM/DWMIP surgery, and LoopKit Karpathy ratchets.

---

## Reading Paths

| Audience | Recommended Path |
|---|---|
| **First-time Developer** | [Executive Summary](#1-executive-summary) → [System Architecture](#2-system-architecture) → [Core Components](#4-core-components) |
| **Quantization / ML Researcher** | [Design Decisions](#3-design-decisions) → [Data Models & Wire Formats](#5-data-models--wire-formats) → [`docs/BENCHMARKS.md`](BENCHMARKS.md) |
| **Agent / MCP Integrator** | [Integration Points](#6-integration-points) → [Security & Verification Model](#8-security--verification-model) → [`AGENTS.md`](../AGENTS.md) |
| **Bare-Metal / GPU Kernel Engineer** | [`ospop_core::pqm`](#41-ospop-core-forbidunsafe_code) → [`kernels/triton/`](#45-gpu-kernels-kernelstriton) → [Performance Characteristics](#7-performance-characteristics) |

---

## 1. Executive Summary

Conventional LLM tooling treats trained weights as opaque floating-point blobs. **Omnispherepop** models neural weight matrices as **content-addressed, diffable, stackable, and auditable source artifacts**:

- **Zero-unsafe core (`#![forbid(unsafe_code)]`):** Every codec, quantizer, Walsh-Hadamard transform, `.ospop.safetensors` reader/writer, DWM projection, LoopKit ratchet, and exact `p/q * 2^m` integer scaler in `ospop-core` compiles without a single `unsafe` block.
- **One execution contract across every surface:** CLI (`ospop`), 14-tool stdio MCP server (`ospop-mcp`), browser sandbox (`site/assets/ospop.js`), and downstream consumers (`llm-belie-fs`) all route through the same typed `Program` → `Runtime::execute` → JSON `Outcome` pipeline.
- **Evidence over assertion:** Every mutation emits deterministic receipts (`round_trip_ok`, `hadamard_orthogonal_ok`, `replay_ok`, `order_invariant`, `deployed_precision_audit`, SHA-256 snapshot identities, and fail-closed `--strict-gate` exit codes).

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Surfaces["Entry Surfaces (Thin Adapters)"]
        CLI["ospop-cli (Clap CLI)"]
        MCP["ospop-mcp (14-Tool Stdio JSON-RPC)"]
        WEB["site/assets/ospop.js (Static Sandbox)"]
        BEL["llm-belie-fs (Downstream Rust/Python Consumer)"]
    end

    subgraph Runtime["Single Execution Truth (ospop-runtime)"]
        PROG["Program Enum"]
        EXEC["Runtime::execute()"]
        OUT["Typed JSON Outcome + Receipts"]
    end

    subgraph Core["Zero-Unsafe Reference Core (ospop-core v1.7.0)"]
        SNAP["snapshot.rs (SHA-256 Identity & Reversible Patch)"]
        ST["safetensors.rs (Strict F32/F16/BF16 Codec)"]
        TERN["ternary.rs + ultragraph.rs (4-trit & 5-trit LUT Codecs)"]
        PTQ["quantize.rs + hadamard.rs (BitNet PTQ, 1D/2D FWHT)"]
        AR["anyrate.rs (1..4 Progressive Residual Planes)"]
        PQM["pqm.rs (Zero-Float Base-2^24 Two-Limb p/q*2^m RNE)"]
        DELTA["delta.rs (1.58b .ospop.safetensors + JNSP Stacking)"]
        DWM["dwm.rs (Ablagent/DWMIP + Deployed-Precision Audit)"]
        LOOP["loopkit.rs (Karpathy Ratchet + llm-wiki Graph)"]
        GRAPH["graph.rs (Set-to-Set Ultra-Graph Reachability)"]
    end

    subgraph Accelerators["Cross-Target Kernels & Verification"]
        TRITON["kernels/triton/pqm_anyrate2_triton.py (0-Float-PTX GPU)"]
        ACAD["ospop-academy (17 Observed-Checkpoint Labs)"]
        DYAD["docs/dyad/ (ModelingToolkit Causal Verification)"]
    end

    CLI --> PROG
    MCP --> PROG
    WEB -. "check-parity.mjs" .-> EXEC
    BEL --> Core
    PROG --> EXEC --> OUT
    EXEC --> Core
    EXEC --> ACAD
    PQM <-. "Bit-Exact RNE Contract" .-> TRITON
    AR -. "Verified By" .-> DYAD
```

---

## 3. Design Decisions

| Decision | Why We Made It | Trade-off Accepted |
|---|---|---|
| **Single `Program` → `Runtime::execute` dispatch** (`crates/ospop-runtime/src/lib.rs`) | Guarantees CLI text, `--json`, and MCP tools can never drift in behavior or output schema. | Adding a new flag touches `Program`, CLI parser, and MCP catalog together. |
| **`#![forbid(unsafe_code)]` in `ospop-core`** (`crates/ospop-core/src/lib.rs:1`) | Eliminates memory safety bugs in binary parsers (`safetensors`), bit-packers, and LUT codecs while still reaching 1.7×–6.5× speedups via compile-time LUTs and radix-8 butterflies. | SIMD intrinsics live in opt-in downstream/hardware crates (`MLX-QUANT`, `llm-belie-fs::asm_neon`, `kernels/triton/`). |
| **5-trit base-243 packing (`3^5 = 243 < 256`)** (`crates/ospop-core/src/ultragraph.rs`) | Reaches `1.60 bpw` (vs `2.00 bpw` for 2-bit packing) with branchless Horner encode and 243×5 compile-time LUT decode. | Requires a 1,215-byte read-only LUT (`PACK5_DECODE_LUT`), trivial in L1 cache. |
| **Base-`2^24` two-limb exact `i64` division for `p/q * 2^m`** (`crates/ospop-core/src/pqm.rs:17`) | Naive `(acc * p) / q` overflows `i64` on SwiGLU `mlp.down_proj` activations (`|x| = 4096` in Q16.16 → `|acc| = 2^34`). Splitting `|acc|` into two 24-bit limbs eliminates overflow up to `|acc| <= 2^37`, `p, q <= 2^31 - 1`, `m in [-62, +31]` with zero floats and exact ties-to-even rounding. | Adds ~2 integer divisions per 64-weight group (amortized across 64 MACs). |
| **Fail-closed `--strict-gate` in `dwm.rs`** (`crates/ospop-core/src/dwm.rs`) | Directional surgery without external behavioral redline evidence must never claim release authorization (`decision = blocked`, exit code `2`). | Requires explicit evidence bundles before automated release promotion. |
| **Static validation before allocation in `safetensors.rs`** | Malformed headers, overlapping byte ranges, or unsupported dtypes fail before allocating tensor buffers. | Rejects non-dense or quantized third-party dtypes (`F32`/`F16`/`BF16` only). |

---

## 4. Core Components

### 4.1 `ospop-core` (`#![forbid(unsafe_code)]`)

| Module | Path | Primary Responsibility & Key Invariants |
|---|---|---|
| `ternary` | `crates/ospop-core/src/ternary.rs` | `Trit::{Neg, Zero, Pos}`, 4-trit/byte branchless pack + 256×4 LUT unpack, strict zero-tail-padding rejection. |
| `ultragraph` | `crates/ospop-core/src/ultragraph.rs` | 5-trit base-243 Horner pack + 243×5 LUT unpack (`1.60 bpw`), A6P Q16.16 `qdelta`, zero-alloc ternary dot products (`zerocpu` validated at boundary). |
| `quantize` | `crates/ospop-core/src/quantize.rs` | Absmean BitNet b1.58 PTQ (`Δ = 0.7 · mean|w|`), strict threshold inequalities, FP64 inner-product accumulation with overflow check. |
| `hadamard` | `crates/ospop-core/src/hadamard.rs` | Radix-8 + radix-2 in-place 1D (`W H`) and 2D (`H_L W H_R`) Walsh-Hadamard transforms; self-inverse `L2` norm conservation (`hadamard_orthogonal_ok`). |
| `anyrate` | `crates/ospop-core/src/anyrate.rs` | Progressive 1–4 plane residual ternary quantization (`arXiv:2611.34402`, `1.6 → 3.2 → 4.8 bpw`) packed into a single `.ospop.safetensors` artifact. |
| `pqm` | `crates/ospop-core/src/pqm.rs` | **New in `v1.7.0`:** Zero-float `pqm_scale_rne_i64`, `pqm_anyrate1_dot_q16`, `pqm_anyrate2_dot_q16`, and `Q_BASE=60060` reduced rational quantizer matching Triton PTX kernels bit-for-bit. |
| `delta` | `crates/ospop-core/src/delta.rs` | Portable `.ospop.safetensors` (`ospop.delta.pack5.v1`) 1.58-bit RLVR/MARL/DWM patch codec + order-independent Joint Null-Space Projection (`--jnsp`, `arXiv:2611.17103`). |
| `dwm` | `crates/ospop-core/src/dwm.rs` | Evidence-first rank-one projection (`W' = W - α d̂ (d̂ᵀ W)`), independent replay verification, `arXiv:2611.00665` 1.58b deployed-precision drift audit, fail-closed policy gate. |
| `loopkit` | `crates/ospop-core/src/loopkit.rs` | Karpathy `autoresearch` monotonic ratchet (`KEEP`/`REVERT`/`BLOCKED`, plateau exit) emitting `llm-wiki` `[[wiki-link]]` Markdown DAGs and Grimoire JSON ledgers. |
| `graph` | `crates/ospop-core/src/graph.rs` | Set-to-set ultra-graph (`id, sources, targets`) with least-fixed-point join reachability and atomic validation before mutation. |
| `snapshot` | `crates/ospop-core/src/snapshot.rs` | Content-addressed immutable weight snapshots (domain-separated SHA-256) and reversible `Patch` diffs bound to `base_id`. |
| `safetensors` | `crates/ospop-core/src/safetensors.rs` | Zero-unsafe `F32`/`F16`/`BF16` reader/writer; rejects non-finite payloads, overlapping ranges, and shape mismatches. |

### 4.2 `ospop-runtime` (`crates/ospop-runtime/src/lib.rs`)
Owns the loaded snapshot session and executes all `Program` variants (`Inspect`, `Quantize`, `AnyRate`, `TritDiff`, `PackDelta`, `ApplyDelta`, `Dwm`, `Loop`, `Lens`, `Diff`, `Prune`, `Learn`, `Explain`).

### 4.3 `ospop-academy` (`crates/ospop-academy/src/lib.rs`)
Data-driven 17-lesson curriculum across 5 tracks whose prerequisites form an `ospop_core::graph` ultra-graph. Every checkpoint evaluates live runtime `Observation` structs rather than static assertions.

### 4.4 `ospop-cli` & `ospop-mcp`
- `ospop` (`crates/ospop-cli/src/main.rs`): Clap CLI sharing the exact JSON payload between human output and `--json`.
- `ospop-mcp` (`crates/ospop-mcp/src/main.rs`): Dependency-light stdio JSON-RPC server exposing **14 tools**; failures return `isError` payloads so autonomous agents can self-correct.

### 4.5 GPU Kernels (`kernels/triton/`)
- `kernels/triton/pqm_anyrate2_triton.py`: Pure-`int64` Triton GPU kernels (`pqm_anyrate1_g64_kernel` and single-pass fused `pqm_anyrate2_g64_kernel`) with `audit_ptx_zero_floats` verifying `0` floating-point PTX instructions.
- `kernels/triton/bench_qwen3_28layer_gpu.py`: End-to-end 28/28-layer (`196/196` base projections) `Qwen/Qwen3-1.7B` RCO `2.97 bpw` GPU benchmark and PTX/Fraction oracle suite.

---

## 5. Data Models & Wire Formats

### 5.1 `.ospop.safetensors` Delta Patch (`ospop.delta.pack5.v1`)
- Standard Safetensors header (`__metadata__` carrying schema version, tensor shape, `group_size`, `pack_mode=pack5`, `hadamard` mode, and BLAKE3/SHA-256 base hash).
- Payload tensors: `trits_packed5` (`U8`, 5 trits/byte) + per-group `scales` (`F32`, one scale per `group_size` weights).
- Multi-plane Any-Rate (`ospop.anyrate.pack5.v1`) stores planes `0..P-1` sequentially so a single file serves `1.6 bpw` (`P=1`), `3.2 bpw` (`P=2`), or `4.8 bpw` (`P=3`) without re-quantizing.

### 5.2 Exact `p/q * 2^m` Group Descriptor
- `w`: `int8` trits `{-1, 0, +1}` (shape `[N, K]`).
- `p`, `q`: positive coprime `int32` (`1 <= p, q <= 2^31 - 1`, `gcd(p, q) == 1`, shape `[N, G]`).
- `m`: signed `int16` dyadic exponent (`-62 <= m <= +31`, shape `[N, G]`).
- Activation boundary: `x_q16` in `int64` Q16.16 (`x * 2^16`). Output `y_q16` in `int64` Q16.16.

---

## 6. Integration Points

| Surface | Transport / Protocol | Entry Point |
|---|---|---|
| **CLI** | POSIX stdout / JSON (`--json`) | `ospop <subcommand>` |
| **MCP Agents** | JSON-RPC 2.0 over stdio (14 tools) | `ospop-mcp` |
| **Rust Crates** | `crates.io` (`ospop-core = "1.7.0"`) | `use ospop_core::{anyrate, delta, dwm, hadamard, loopkit, pqm};` |
| **Agent Skills** | `npx skills add 8b-is/omnispherepop` | `skills/omnispherepop/SKILL.md` |
| **Browser Sandbox** | Static ES module parity-checked against Rust | `site/assets/ospop.js` + `scripts/check-parity.mjs` |
| **G8T.is Capsules** | Verified zero-float C64 Rust micro-kernels | `ospop_pack4_branchless`, `ospop_pack5_horner_u8`, `ospop_unpack5_lane_i8`, `ospop_pqm_scale_rne_i64`, `ospop_pqm_anyrate2_dot_q16`, `ospop_fwht4_parseval_q16` |

---

## 7. Performance Characteristics (Measured)

### 7.1 `ospop-core` CPU Kernel Speedups (`v1.6.0+`, release `black_box`, `65,536` weights)

| Kernel | Speedup vs `v1.5.0` | Measured Latency | Optimization |
|---|---:|---:|---|
| `unpack5_trits` | **6.48×** | `15.9 µs` | Compile-time `243×5` LUT (`PACK5_DECODE_LUT`) |
| `unpack4_trits` | **5.79×** | `26.6 µs` | Compile-time `256×4` LUT |
| `pack4_trits` | **5.44×** | `6.4 µs` | Branchless bit-masking |
| `pack5_trits` | **2.75×** | `12.8 µs` | Branchless Horner base-3 evaluation |
| `fwht_blocks` (1D) | **2.13×** | `154.8 µs` | Radix-8 in-place butterfly passes |
| `dot_ternary_i8` | **1.95×** | `2.65 µs` | Zero-allocation direct accumulation |
| `fwht_2d` | **1.88×** | — | Radix-8 row/column passes |
| `anyrate_3p_had` | **1.68×** | — | Fused plane extraction + LUT unpack |

### 7.2 Full-Model Empirical Highlights (`Qwen/Qwen3-1.7B` & `Qwen2.5-1.5B`, Colab T4 — see [`docs/BENCHMARKS.md`](BENCHMARKS.md))
- **Sub-3-bit Zero-Shot PTQ Breakthrough (`0` training):** `2.80 bpw` RCO top-21 hits `14.6%` (`KL 6.28`) vs reverse causal control `0.0%` (`KL 13.32`); `2.97 bpw` RCO top-24 hits `20.8%` (`4-num = 8.3%`, matching `3.20 bpw`).
- **Zero-Interference Dual-Skill Stacking:** `cos(ΔW_math, ΔW_marl) = -0.00001` across all 28 layers (`196` matrices), preserving `33.3%` Countdown Math and `50.0%` `s3-maze` simultaneously.
- **Exact `p/q * 2^m` Oracle Parity:** `max_abs_diff = 0` across `20,020` `fractions.Fraction` Python vectors + `10,000` `i128` Rust vectors including SwiGLU `|x| = 4096`.

---

## 8. Security & Verification Model

1. **Memory Safety:** `#![forbid(unsafe_code)]` enforced at crate root in `ospop-core`.
2. **Input Hygiene:** Safetensors header bounds, overlap detection, dtype allowlist (`F32`/`F16`/`BF16`), and finite-value checks run before payload consumption.
3. **Fail-Closed Policy Gates:** `ospop dwm --strict-gate` returns exit code `2` and `authorization: "not_granted"` whenever external redline evaluation receipts are absent.
4. **Cross-Language Parity & Ownership Integrity:** CI runs `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace` (`57/57`), `node scripts/check-parity.mjs`, and `bash scripts/sync-owners.sh --check`.

---

## 9. Troubleshooting & Common Pitfalls

| Symptom | Root Cause | Fix |
|---|---|---|
| `safetensors: unsupported dtype` | Model uses `Q4_K_M`, `F8_E4M3`, or integer tensor | Convert to dense `F32`/`F16`/`BF16` safetensors before passing to `--file`. |
| `ospop dwm --strict-gate` exits `2` | Missing external behavioral redline evidence (expected fail-closed behavior) | Supply verified redline evaluation receipts or drop `--strict-gate` for exploratory dry runs. |
| `hadamard: block size must be power of two` | `--group-size` is not a power of 2 or does not divide tensor width | Use power-of-2 block sizes (`32`, `64`, `128`, `256`). |
| `pqm_scale_rne_i64` saturates on custom test | Mathematical output `acc * p * 2^m / q` exceeds `i64::MAX` | Ensure Q16.16 product fits in signed 64-bit integer (`|acc| <= 2^37`, reasonable `m`). |

---

## 10. Glossary

- **Any-Rate Residual Ternary:** Nested sequence of balanced ternary planes `W ≈ Σ_k s_k T_k` stored in one artifact (`1.6 → 3.2 → 4.8 bpw`).
- **DWM / DWMIP:** Directional Weight Modification Interchange Protocol (`W' = W - α d̂ (d̂ᵀ W)` with replay receipts and fail-closed gates).
- **JNSP:** Joint Null-Space Projection for order-independent stacking of multiple 1.58-bit skill patches.
- **LoopKit:** Autonomous Karpathy `autoresearch` ratchet paired with a `[[wiki-link]]` experiment graph and append-only Grimoire manifests.
- **`p/q * 2^m` RNE:** Exact rational dyadic scaling with round-to-nearest ties-to-even and zero floating-point arithmetic.
- **RCO:** Reverse-Cumulative-Output layer sensitivity ranking used to allocate 2 planes to high-leverage layers and 1 plane to low-sensitivity layers (`2.97 bpw`).
