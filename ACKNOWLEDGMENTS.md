# Acknowledgments

Omnispherepop is built with [8b.is](https://8b.is) and
[Standard Galactic](https://github.com/standardgalactic), and it stands on other
people's work. Every dependency below is linked to its source, because a project
that compresses things should not be sloppy about provenance.

## Built with

| Project | What we use it for | Source |
|---|---|---|
| 8b.is | engineering, infrastructure, the ultra-graph kernels | https://8b.is |
| Standard Galactic | engineering, review, infrastructure | https://github.com/standardgalactic |

## Crates and code

| Crate / project | Role here | Source | License |
|---|---|---|---|
| [`zerocpu`](https://github.com/8b-is/ultra-graph/tree/main/rust/zerocpu) | 5-trit packing (1.6 bits/value) and the A6P Q16.16 quantizer, used by `--scheme qdelta` | https://github.com/8b-is/ultra-graph | MIT |
| [`serde`](https://github.com/serde-rs/serde) | parsing the safetensors header and JSON outcomes | https://github.com/serde-rs/serde | MIT OR Apache-2.0 |
| [`serde_json`](https://github.com/serde-rs/json) | the same, for JSON | https://github.com/serde-rs/json | MIT OR Apache-2.0 |
| [`sha2`](https://github.com/RustCrypto/hashes/tree/master/sha2) | content-addressed snapshot identity | https://github.com/RustCrypto/hashes | MIT OR Apache-2.0 |
| [`clap`](https://github.com/clap-rs/clap) | the `ospop` command line | https://github.com/clap-rs/clap | MIT OR Apache-2.0 |

## Ideas and formats

| Project | What we took from it | Source |
|---|---|---|
| [BitNet](https://github.com/microsoft/BitNet) | ternary `{-1, 0, +1}` weights (b1.58) and the straight-through estimator idea | https://github.com/microsoft/BitNet |
| [safetensors](https://github.com/huggingface/safetensors) | the file format this project reads | https://github.com/huggingface/safetensors |
| [g8t.is](https://g8t.is) | the pure-Rust capsule registry; Omnispherepop capsules are published there and mint FKN | https://g8t.is |
| [Foken](https://github.com/8b-is/foken) | token accounting; see `docs/FKEN.md` for measured FOKENS | https://github.com/8b-is/foken |
| [ruflo](https://github.com/ruvnet/ruflo) | the agent swarm harness this project's MCP server plugs into | https://github.com/ruvnet/ruflo |
| [ultra-graph](https://github.com/8b-is/ultra-graph) | ultra-edges as set-to-set wiring, and the Memnet idea | https://github.com/8b-is/ultra-graph |
| [Ablagent](https://github.com/Blackfrost-AI/Ablagent) | DWMIP evidence-first Domain Weight Modification protocol, rank-one `W' = W - α d (dᵀ W)` contract, and fail-closed policy gate semantics (Apache-2.0) | https://github.com/Blackfrost-AI/Ablagent |
| [Harness, Loop, Graph](https://x.com/0xWhitemon/status/2119430401701621865) | Three-layer agent engineering taxonomy (environment, verifiable evidence loop, dependency graph) applied to weight engineering | https://x.com/0xWhitemon |
| [Karpathy `autoresearch` & `llm-wiki`](https://github.com/karpathy) | Autonomous ratchet loop (`KEEP`/`REVERT` frontier + hard plateau exit) and compounding `[[wiki-link]]` Markdown experiment knowledge graph (`loopkit`) | https://github.com/karpathy |
| [`llm-belie-fs`](https://github.com/peterlodri-sec/llm-belie-fs) | Append-only Grimoire experiment receipts, spherepop ternary weight-beliefs ablation lineage, and multi-stage model modification workflows | https://github.com/peterlodri-sec/llm-belie-fs |

## Tooling

| Tool | Role | Source |
|---|---|---|
| [actionlint](https://github.com/rhysd/actionlint) | workflow linting in CI | https://github.com/rhysd/actionlint |
| [GitHub Actions](https://github.com/features/actions) | CI, Pages, release matrix | https://github.com/actions |
| [Codeberg](https://codeberg.org) | canonical git host | https://codeberg.org |

## Trademarks

"Omnispherepop" and its logo are used under the policy in `TRADEMARK.md`. Every
project named above belongs to its respective owners; nothing here implies
endorsement.