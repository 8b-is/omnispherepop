# CaveCrew Ultra Protocol & SOTA Evolution Rubric

## 1. Caveman-Ultra Board Grammar

Every swarm board post follows strict telegraphic compression (zero filler, zero XML, max signal):

```text
@coordinator DONE <repo> vX.Y.Z
+ files: <path1>, <path2>
+ metrics: <exact numbers>
+ gates: test=<N>/<N> clippy=0 nostd=PASS sync=OK
! risks: none | <actionable item>
```

## 2. Standard CaveCrew Roster

| Worker | Role | Ownership | Workspace Mode |
| :--- | :--- | :--- | :--- |
| `cave-phx` | PHX Core + MCP Evolver | `~/security/phx` only | `inherit` |
| `cave-ospop` | Omnispherepop Kernels + CLI Evolver | `~/workspace/peterlodri-sec/omnispherepop` only | `inherit` |
| `cave-audit` | Read-Only Security & Chore Auditor | Read-only across both repos | `inherit` |
| `coordinator` | Skill/Workflow Author, Capsule Minter, Release Captain | Merges findings, mints `g8t.is`, tags, pushes, anchors MEM8 | host |

## 3. SOTA Evolution Brainstorm Rubric

Before spawning a wave, score candidate ideas on 5 binary criteria (ship only ideas hitting **>= 4/5**):
1. **Zero-Float Exactness (`FP_OPS = 0`):** Compiles cleanly with `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::float_arithmetic)]`.
2. **Real Compression or Accuracy Win:** Beats baseline apples-to-apples (e.g., `>= 4×` lower MSE or `>= 10×` smaller bytes).
3. **Wire & Cross-Backend Proof:** Produces valid `.safetensors` / `8BQ0` / `PhxFrame64 (0x62)` AND passes 4-backend `PHX-USP` (`Cpu == Apple == Amd == Nvidia`) parity.
4. **Runnable Surface:** Exposed via CLI subcommand (`ospop ...`) or MCP tool (`phx-mcp`) + release benchmark example.
5. **Capsule-Extractable:** Yields at least one pure-Rust `(u64, u64) -> u64` inner-loop primitive eligible for `1/1 cycle/op` `g8t.is` minting.

## 4. Multi-Remote Release Order

1. `8b-is/omnispherepop`: `git push codeberg main vX.Y.Z` → `git push origin main vX.Y.Z` → `git push peter main vX.Y.Z`
2. `8b-is/phx`: `git push origin main vX.Y.Z` → `git push mirror main vX.Y.Z`
3. Anchor final receipt via `smart-tree` `memnet {operation: "teach"}`.
