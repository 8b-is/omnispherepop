# Harness, Loop, Graph: Engineering Reliable AI Agents & Weight-Programming Systems

> Inspired by [@0xWhitemon's *Harness, Loop, Graph*](https://x.com/0xWhitemon/status/2119430401701621865) — *"Environment, then feedback, then flow."* Here is how those three architectural layers govern both autonomous coding agents and **Omnispherepop (`ospop`)** weight engineering.

---

## The 30-Second Version

When an AI agent fails, most teams rewrite the prompt or swap the model. Usually the bug is in the **system around the model** — split cleanly into three layers:

| Layer | Question It Answers | What It Gives the Agent | Omnispherepop Concrete Implementation |
|---|---|---|---|
| **1. Harness** | *What CAN the agent do?* | Environment, tools, memory, walls, traces | `ospop-cli`, `ospop-mcp` (12 narrow tools), `#![forbid(unsafe_code)]`, `AGENTS.md` + `llms.txt` map, content-addressed `Snapshot` receipts |
| **2. Loop** | *How does it know it's RIGHT?* | Verifiable evidence, expected-vs-saw feedback, hard exits | Deterministic unit/parity tests (`check-parity.mjs`), exact AST math verifiers (Dr. GRPO), independent replay + fail-closed `ospop dwm --strict-gate` (exit `2`) |
| **3. Graph** | *What happens NEXT?* | Bounded parallel nodes, real dependencies, frozen passed gates, undo-priced review | Composable `ospop` pipeline (`inspect → hadamard/quantize → trit-diff → pack-delta → dwm → apply-delta`), `ospop_core::graph` ultra-edges, orthogonal multi-skill patch stacking |

---

## Layer 1: Harness (Environment, Contracts, Walls)

Remove the model from your architecture diagram — everything still on the page is the **harness**.

The 6 parts of a real harness in Omnispherepop:
1. **Contract (`done_when`):** Every operation in `Program` returns typed, verifiable metrics (`sparsity`, `mse`, `round_trip_ok`, `replay_ok`, `decision.status`) — never vibes.
2. **Map, not a manual:** `AGENTS.md` and `llms.txt` stay concise and point to `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, and `docs/STATUS.md` so the agent spends its attention budget on work, not prose.
3. **Narrow tools:** `ospop-mcp` exposes **12 focused tools** (`ospop_quantize`, `ospop_trit_diff`, `ospop_pack_delta`, `ospop_dwm`, …) with explicit schemas and fail-closed errors — every tool shares one `Runtime::execute` core.
4. **Memory on disk:** Artifacts, `.ospop.safetensors` patches, benchmark JSONs, and git commits preserve exact state across crashes or handoffs.
5. **Walls ("Write It Twice"):** Prose rules in `AGENTS.md` are paired with hard CI checks (`#![forbid(unsafe_code)]`, `cargo clippy -D warnings`, `sync-owners.sh --check`, `check-parity.mjs`). Even on the day a model ignores the guide, the wall holds.
6. **Traces:** Every `ospop --json` invocation emits a complete, reproducible receipt with snapshot digests.

---

## Layer 2: Loop (Loop on Evidence, Not Confidence)

> *"Don't loop on confidence, loop on evidence. 'The agent says it's done' is not a stop condition. Tests passing is."*

Ranking evidence from strongest to weakest:
1. **Deterministic checks (strongest):** `cargo test --workspace`, Rust↔JS kernel parity (`node scripts/check-parity.mjs`), exact `Fraction` AST verification in Countdown Dr. GRPO, and `ospop dwm` independent replay (`replay_max_abs_err <= 1e-6`).
2. **Observable traces:** Recorded rollout logs, exact trit-flip statistics (`0.115%` math / `0.054%` MARL), and Hugging Face committed receipts.
3. **Independent review:** Separate context or external redline holdout banks (`ospop dwm --strict-gate` refuses to mark an edit release-eligible without them).
4. **Self-report (weakest — rejected):** *"Looks compressed!"* or *"Should pass!"*

**Exits prevent cost leaks:** In RLVR and MARL training, monitor KL divergence and dead-end repetitions; if two consecutive cycles produce the exact same failure signature, stop and diagnose the layer (environment/verifier/format) rather than burning compute.

---

## Layer 3: Graph (Parallel Workers, Frozen Gates, Undo-Priced Control)

A loop is a 1-node graph with a self-edge. Upgrade to a **graph** when distinct stages fail independently or benefit from isolated contexts:

- **The Early-Start Test:** Delete any dependency arrow where Node B doesn't truly need Node A's output. For example, training orthogonal 1.58-bit skill patches (`Δ_math_1.58b` and `Δ_marl_1.58b`) runs completely independently from the frozen `W_base` snapshot, then merges deterministically via `ospop apply-delta`!
- **Deterministic code for deterministic work:** Packing 5 trits per byte, computing Walsh-Hadamard transforms, checking snapshot hashes, and verifying DWM rank-one projections are pure Rust functions — never ask an LLM to eyeball arithmetic.
- **Freeze passed gates:** Once a `.ospop.safetensors` patch passes `round_trip_ok: true` and its benchmark gate, treat the patch as an immutable content-addressed artifact.
- **Price human review by undo cost:**
  - *One-click undo* (docs, tests, synthetic demo runs) → ship on green CI.
  - *Cleanup undo* (new `Program` op, MCP schema, kernel refactor) → green CI + parity check + independent review.
  - *No undo* (public model weight release / safety-critical DWM deployment) → fail-closed gate (`authorization: "not_granted"`) + explicit human sign-off.

---

## Diagnostic Checklist: Which Layer Broke?

| Symptom | Broken Layer | Fix |
|---|---|---|
| Agent guesses compression ratios instead of measuring | **Harness (tools)** | Wire `ospop-mcp` and require `--json` tool receipts |
| "Done" claims drift from real numbers | **Loop (check)** | Gate on `cargo test` + `check-parity.mjs` + `round_trip_ok` |
| Shared-board swarm agents spam and anchor on first post | **Graph (context & reward)** | Separate agent contexts + causal information-gain board utility |
| Fine-tuning for skill B degrades skill A | **Graph (modularity)** | Train separate `.ospop.safetensors` deltas from frozen `W_base` and stack orthogonally |
