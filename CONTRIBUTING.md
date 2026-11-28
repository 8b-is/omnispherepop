# Contributing to Omnispherepop (`ospop`)

Thanks for building with us. Omnispherepop is jointly owned and Apache-2.0 / MIT dual-licensed; see [`GOVERNANCE.md`](GOVERNANCE.md) and [`OWNERS.toml`](OWNERS.toml).

---

## Development Setup & Local Gates

No accounts, API keys, or external downloads are needed: the demo snapshot is deterministic and `examples/tiny-gpt2.safetensors` is committed for real checkpoint tests.

```bash
# Rust workspace (MSRV 1.78, zero unsafe in ospop-core)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Identity, static site, and Rust <-> JS kernel parity gates
bash scripts/sync-owners.sh --check
bash scripts/build-site.sh
node scripts/check-parity.mjs
```

---

## Our Engineering Philosophy: Harness → Loop → Graph

We structure every contribution around three layers (inspired by [@0xWhitemon's *Harness, Loop, Graph*](docs/articles/02-harness-loop-graph-for-weight-engineering.md)):

1. **Harness (Environment & Contracts):**
   - One operation set: add new operations to `Program` in `crates/ospop-runtime`, never only in a single adapter. CLI (`ospop`), MCP (`ospop-mcp`), and browser (`site/`) stay synchronized.
   - `#![forbid(unsafe_code)]` in `crates/ospop-core` (zero external runtime dependencies in `ospop-core`).
   - Explicit contracts and fail-closed errors (`String` messages citing the offending value; no `unwrap()` on user input).
2. **Loop (Evidence, Not Vibes):**
   - Every user-visible claim, benchmark, or DWM intervention must be produced by code that runs and verifies deterministically.
   - Write the check before the code: tests assert computed invariants (`round_trip_ok`, `replay_ok`, `hadamard_orthogonal_ok`, exact Rust↔JS parity) rather than copy-pasted numbers.
   - For DWM / Ablagent operations (`ospop dwm`), preserve fail-closed gate semantics: structural replay never substitutes for behavioral holdout evidence.
3. **Graph (Bounded, Composable Modules):**
   - Keep `ospop-core` primitives small and composable (`ternary`, `quantize`, `hadamard`, `delta`, `dwm`, `ultragraph`, `snapshot`, `graph`, `safetensors`).
   - Do not break `.ospop.safetensors` (`ospop.delta.pack5.v1`) backward compatibility without bumping the format version.

---

## Common Contribution Workflows

### Adding a new weight operation
1. Implement the pure, zero-unsafe primitive and unit tests in `crates/ospop-core/src/`.
2. Add the `Program` variant and execution branch in `crates/ospop-runtime/src/lib.rs`.
3. Wire the CLI subcommand in `crates/ospop-cli/src/main.rs` (human + `--json` + `--eli5`).
4. Expose the matching tool in `crates/ospop-mcp/src/main.rs` and update `catalog_matches_the_runtime`.
5. Update `skills/omnispherepop/SKILL.md`, `agent-plugin/skills/omnispherepop/SKILL.md`, and `README.md`.

### Adding an Academy lesson
1. Add a `Lesson` entry to `LESSONS` in `crates/ospop-academy/src/lib.rs` with a real `lab_target` and an observed `Checkpoint`.
2. Keep `curriculum_graph` acyclic and verify with `cargo test -p ospop-academy`.
3. Run `bash scripts/build-site.sh` to regenerate the static academy pages.

### Adding a notebook or educational article
- Place standalone Colab/Jupyter notebooks in `notebooks/` (free T4 GPU friendly, deterministic seeds, zero hardcoded secrets).
- Place deep-dive guides in `docs/articles/` and link them in `README.md` and `site/index.html`.

---

## Commit Hygiene & DCO Sign-off

Sign off every commit with DCO (`-s`) to record agreement to [`CLA.md`](CLA.md):

```bash
git commit -s -m "feat(core): add evidence-first DWM rank-one projection"
```

- Subject format: `type(scope): imperative summary`, ≤ 72 characters (`feat`, `fix`, `docs`, `refactor`, `test`, `chore`).
- Never hardcode personal URLs or duplicate license/owner identity outside `OWNERS.toml` (`bash scripts/sync-owners.sh --check` enforces this in CI).
