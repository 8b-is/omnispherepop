---
name: triangle-of-elders
description: Orchestrate Antigravity as Lead Architect consulting DeepSeek-V4.1-Flash (AMD Developer Token Lab) and Nemotron (NVIDIA Developer NIM) in parallel ("Triangle of Elders"), then executing bounded work via CaveCrew swarm workers to minimize Gemini quota while maximizing SWE quality.
---

# Triangle of Elders + CaveCrew Swarm

Use this skill to maximize SWE depth, architectural rigor, and execution speed while conserving Gemini Ultra weekly quota.

## Architecture

1. **Apex — Antigravity (Lead Architect & Final Judge)**
   - Owns final architecture, tool verification, real file edits, tests, and release gates.
   - Never wastes Gemini tokens on brute-force brainstorming, long boilerplate drafts, or single-perspective audits when the two Elders can run in parallel for free.
2. **Elder 1 — DeepSeek-V4.1-Flash (AMD Developer Token Lab)**
   - Default model: `DeepSeek-V4.1-Flash` (`<1s` latency).
   - Role: Fast SWE implementation proposals, edge-case checklists, UI/UX copy, test cases.
   - Key lookup: `$AMD_TOKENLAB_API_KEY` or `~/.config/amd-tokenlab/api_key`.
3. **Elder 2 — Nemotron (NVIDIA Developer NIM)**
   - Default model: `nvidia/nemotron-3.5-lightning-30b-a3b` (heavy mode: `--nv-model nvidia/nemotron-3-ultra-550b-a55b`).
   - Role: Deep reasoning, zero-float / `#![no_std]` invariants, security & concurrency critique, alternative designs.
   - Key lookup: `$NVIDIA_API_KEY` or `~/.config/nvidia-nim/api_key`.
4. **Execution Layer — CaveCrew Swarm Workers**
   - Once Antigravity synthesizes the Elders' verdicts into a crisp plan, fan out independent bounded tasks to CaveCrew workers (`swarm` when `/swarm` is active, or `invoke_subagent` with `Model: "flash"` / `"inherit"`).
   - Enforce Caveman-Ultra compact handoffs (exact file paths, invariants, pass/fail gate, zero fluff).

## Hard Boundaries

- **Dev-Time Only**: AMD Token Lab and NVIDIA NIM are **strictly dev-time engineering assistants**. Never embed cloud API calls or keys in end-user local companion runtimes (`kin-server`, `kin-core`, `ospop`, `phx`).
- **Zero Secret Leakage**: Always pass `Authorization: Bearer ...` via `curl --config -` stdin — never on CLI argv, never printed, never committed to git or MEM8.
- **8b.is Invariants**: Zero floating-point arithmetic (`FP_OPS = 0`) in core crates, zero purple in UI palettes (`#0b1116` slate, `#4ecdc4` cyan, `#2ecc71` emerald, `#f39c12` amber), zero XML.

## Workflow

### Step 1 — Convene the Elders in Parallel
Run the council script before heavy coding or design decisions:

```bash
~/.gemini/config/skills/triangle-of-elders/scripts/elders_council.sh \
  --topic "Optimize kin-desktop launcher + Web UI telemetry" \
  --context "Pure Rust, 0 external crates, 0 floats, 0 purple"
```

### Step 2 — Antigravity Lead Synthesis
- Compare **DeepSeek-V4.1-Flash** (fast SWE) vs **Nemotron** (deep audit).
- Resolve conflicts using real codebase evidence (`read_file`, `cargo test`, `clippy`).
- Lock 3–5 concrete, non-overlapping tasks.

### Step 3 — CaveCrew Swarm Execution
- Dispatch independent tasks to CaveCrew workers (or parallel tool calls for small 1–3 file changes).
- Require every worker to return: changed files, test/clippy pass counts, and any remaining risks in ≤6 lines.

### Step 4 — Final Verification & Release Gate
- Run `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and live smoke checks.
- Mint `g8t.is` capsules for new zero-float primitives, bump version, tag, push, and anchor receipt in MEM8.
