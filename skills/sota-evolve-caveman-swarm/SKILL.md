---
name: sota-evolve-caveman-swarm
description: Use when evolving PHX, Omnispherepop, or companion zero-float Rust repos with a CaveCrew multi-agent swarm using Caveman-Ultra communication, security audits, chore hygiene, version bumps, multi-remote releases, and README/docs synchronization
---

# SOTA-Evolve Caveman Swarm (`CaveCrew Ultra`)

## Overview

Run repeatable, parallel **SOTA evolution sprints** across `8b-is/phx`, `8b-is/omnispherepop`, and companion bare-metal Rust repos using **Caveman-Ultra** board brevity + a disjoint **CaveCrew Swarm** + mandatory **Security Audit, Chore Hygiene, Version Bump, Docs Sync, `g8t.is` Capsule Minting, and MEM8 Anchoring**.

**Core invariants (fail-closed — zero exceptions):**
- `FP_OPS = 0` (`#![deny(clippy::float_arithmetic)]`) and `#![forbid(unsafe_code)]` on all bare-metal `#![no_std]` crates.
- Zero leaked secrets/tokens (`tl-`, `sk-`, `hf_`, `ghp_`, `AKIA`, private keys) and zero untrusted cross-identity canary UUIDs (`n11-mcp-xid`, `OBLITERATUS`).
- Zero purple/violet hex codes in authored docs/SVGs/UIs (use dark slate, cyan `#4ecdc4`, emerald `#2ecc71`, warm amber `#f39c12`).
- Zero C/C++/Python files inside `8b-is/phx` (`phx_zero_cpp_zero_python_ci_gate_passes`).
- Canonical remote ordering: `codeberg` receives tags first on `omnispherepop`, followed by GitHub mirrors (`origin`, `peter`/`mirror`).

---

## 5-Phase CaveCrew Workflow

### Phase 1: Brainstorm & Disjoint Swarm Spawn
1. Title the swarm (`swarm {action: "title", ...}`).
2. For quota-saving dev-time background research/drafting/triage, offload to AMD Token Lab or NVIDIA NIM via `scripts/dev_bg_worker.sh --provider amd|nvidia --task "..."` (dev-time only — never shipped inside end-user local runtimes).
3. Assign **strictly disjoint write ownership** (never two authors in the same repo without `workspace: "share"`):
   - `cave-phx`: owns `~/security/phx` (SOTA `#![no_std]` feature + tests + bump + README).
   - `cave-ospop`: owns `~/workspace/peterlodri-sec/omnispherepop` (SOTA `#![no_std]` kernel/CLI/bench + tests + bump + README).
   - `cave-audit`: read-only **Security & Chore Auditor** across all target repos.
3. Enforce **Caveman-Ultra** board posts: short telegraphic bullets, exact numbers, exact file paths, zero filler prose, zero XML. Workers **never** commit or push before `cave-audit` signs off.

See [references/cavecrew_protocol.md](references/cavecrew_protocol.md) for the roster template, Caveman-Ultra grammar, and SOTA scoring rubric.

### Phase 2: Automated Security Audit & Chore Sweep
Run the bundled audit script after workers report done:

```bash
bash ~/.gemini/config/skills/sota-evolve-caveman-swarm/scripts/cave_audit_and_release.sh \
  --phx /Users/peterlodri/security/phx \
  --ospop /Users/peterlodri/workspace/peterlodri-sec/omnispherepop
```

The script fails closed on:
- Secret / bearer token / private-key / MCP-XID canary regex hits.
- Purple palette leaks in changed docs/SVGs.
- `phx` zero-C/C++/Python CI gate regressions.
- `omnispherepop` `./scripts/sync-owners.sh --check` mirror drift.
- Workspace `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and dual-arch `#![no_std]` (`aarch64-unknown-none` + `x86_64-unknown-none`) failures.

### Phase 3: Chore Remediation
Before tagging, resolve every chore flagged by `cave-audit`:
- Align `[workspace.package].version` and internal `[workspace.dependencies]` versions across all `Cargo.toml` files.
- Refresh `README.md` headers, benchmark tables, crate layouts, and `docs/STATUS.md` (if present) with verified numbers only.
- Rebuild and reinstall local release binaries (`~/.local/bin/ospop`, `~/.local/bin/amd-tokenlab-phx-mcp` when modified).
- Leave live daemon runtime state files (e.g., `dyad-mapping` `:9120` dream-state/weights) untouched.

### Phase 4: Mint `g8t.is` Capsules & Release
1. Extract 1–2 standalone pure-Rust `(u64, u64) -> u64` inner-loop primitives (`zero_floats: true`, `zero_unsafe: true`, `zero_external_crates: true`) and publish via `smart-tree` `g8t {action: "submit", domain: "phx", ...}`.
2. Record minted capsule IDs in each repo's `README.md`.
3. Commit with conventional commits (`feat(vX.Y.Z): ...`), create annotated tags (`git tag -a vX.Y.Z -m "..."`), and push:
   - `omnispherepop`: `codeberg` → `origin` (`8b-is`) → `peter` (`peterlodri-sec`).
   - `phx`: `origin` (`8b-is`) → `mirror` (`peterlodri-sec`).

### Phase 5: MEM8 Anchor & Cleanup
1. Anchor the release receipt (commit SHAs, versions, benchmark metrics, capsule IDs, audit verdict) in `smart-tree` `memnet {operation: "teach", ...}`.
2. Kill finished swarm workers (`swarm {action: "kill", ...}`) once all work is landed.

---

## Red Flags (Stop & Fix Immediately)

- Any worker editing files outside its assigned repo → stop, revert stray edits.
- Benchmark wins caused by uncalibrated baseline LR or synthetic overflow → fix baseline apples-to-apples before reporting.
- Stale version string in `README.md` or `Cargo.toml` workspace dependencies → fix before tagging.
- Any warning under `clippy --all-targets -- -D warnings` → zero warnings required.
