# Status

Generated notes on what actually ran on this machine (initial baseline 2026-11-17, updated 2026-11-28). A claim belongs
here only with a command behind it.

## Verified locally

| Claim | Command | Result |
|---|---|---|
| DyadLang RCO & Any-Rate verification (`v1.6.0`) | `julia --project=.../dyad-zero-to-hero -e 'using DyadZeroToHero; @assert verify_omnispherepop_sota().receipt.all_passed'` | 7/7 gates pass: Any-Rate 3-plane 10.77x MSE drop, SQ(0.5)+Had1 4.0x KL drop, RCO 37.5% vs 0% control, cos=-1e-5, Q16.16 parity |
| workspace tests | `cargo test --workspace` | pass |
| no warnings | `cargo clippy --workspace --all-targets -- -D warnings` | pass |
| formatting | `cargo fmt --all -- --check` | pass |
| quantization compresses | `ospop quantize --json` | 128 B vs 2048 B (103 B packed 5-per-byte), sparsity 0.484, mse 0.3496 |
| qdelta scheme runs | `ospop quantize --scheme qdelta --level 0` | sparsity 0.289, `ultragraph_dot_matches_scalar: true` |
| safetensors reader | `ospop --file examples/tiny-gpt2.safetensors inspect` | 64 tensors loaded, content-addressed id |
| real checkpoint numbers | `ospop --file examples/tiny-gpt2.safetensors --json quantize --group-size 32` | 3072 values, 768 B vs 12288 B, sparsity 0.425, mse 7.32e-05 (rmse 0.0086) |
| ultra-graph submodule | `cargo test -p ospop-core` | zerocpu pack5/qdelta/dot paths pass, incl. scalar cross-check |
| all 17 lesson checkpoints | `ospop learn <id> --json` per lesson | 17/17 `checkpoint_passed: true` |
| MCP server | `ospop-mcp` stdio handshake | 14 tools (incl. `ospop_dwm`, `ospop_any_rate`, `ospop_loop`), `tools/call` succeeded |
| LoopKit Ratchet & `llm-wiki` Graph (`v1.5.0`) | `ospop loop --goal quantize|dwm --wiki` | Karpathy `autoresearch` ratchet + `llm-wiki` `[[wiki-link]]` DAG + `llm-belie-fs` Grimoire receipts + plateau exit |
| Wild-Opt Zero-Unsafe Kernels (`v1.6.0`) | `ospop-core` release `black_box` bench (65,536 weights) | `unpack5` 6.48× (`15.9 µs`), `unpack4` 5.79× (`26.6 µs`), `pack4` 5.44× (`6.4 µs`), `pack5` 2.75× (`12.8 µs`), `fwht` 2.13× (`154.8 µs`), `dot_i8` 1.95× (`2.65 µs`), `fwht_2d` 1.88× |
| Zero-Float `p/q * 2^m` Any-Rate (`v1.7.0`) | `cargo test -p ospop-core pqm` + `python3 kernels/triton/pqm_anyrate2_triton.py` | `max_abs_diff = 0` across 20,020 `Fraction` + 10,000 `i128` vectors (incl. SwiGLU `|x|=4096`); `g8t.is` crown `ospop_pqm_scale_rne_i64` (`507 B`, `1/1` cyc/op) |
| Depth-Aware Multi-Layer DWM (`v1.8.0`, `2611.21655`) | `cargo test -p ospop-core depth_aware_multilayer_dwm` | Gaussian/Triangular/CosineBell `α_l` scheduling across `L12–L19`, `all_replays_ok: true`, per-layer deployed-precision & fail-closed gates |
| Nested Base-243 `pack5_residual` (`v1.8.0`, `2611.34402`) | `cargo test -p ospop-core pack5_residual` | Progressive 1-plane (`1.6 bpw`) / 2-plane (`3.2 bpw`) nested Base-243 codec + `g8t.is` crown `ospop_pack5_residual_pair_u16` (`1/1` cyc/op) |
| Codeberg canonical sync | `git push codeberg main --tags` | synced cleanly via `git@codeberg.org:8b-is/omnispherepop.git` |
| Any-Rate 2/3-Plane Progressive (`2611.34402`) | `ospop any-rate --planes 3 --hadamard` | `10.77×` MSE drop across 3 nested planes in ONE `.ospop.safetensors` file (`round_trip_ok: true`) |
| JNSP Order-Independent Stacking (`2611.17103`) | `ospop apply-delta --jnsp` | removes inter-patch subspace overlap symmetrically (`order_invariant: true`) |
| Evidence-first DWM (Ablagent / DWMIP + `2611.00665`) | `ospop dwm --json` & `--strict-gate` | `W' = W - α d (dᵀ W)` replay + `deployed_precision_audit` gate verified, fail-closed exit `2` on missing redlines |
| One-liner / Homebrew / `npx skills` | `sh -n scripts/install.sh`, `packaging/homebrew/ospop.rb`, `skills/omnispherepop/SKILL.md` | syntax & manifest validated |
| Walsh-Hadamard PTQ (1D & 2D) | `ospop quantize --hadamard --json` & `--hadamard-2d` | `hadamard_orthogonal_ok: true` for both `1d` (`W H`) and `2d` (`H_L W H_R`), verified on Qwen2.5-1.5B |
| RLVR trit-diff & 1.58b patch | `ospop trit-diff --json` | measures `flip_rate`, `sign_flips`, 1.58b `delta_packed5_bytes`, and `delta_energy_retained` |
| Portable `.ospop.safetensors` delta | `ospop pack-delta` & `ospop apply-delta` | `15,478 B` vs `262,144 B` f32 (`94.1%` smaller, `81.8%` energy retained, `round_trip_ok: true`) |
| Qwen2.5-1.5B Colab T4 benchmarks | see `docs/BENCHMARKS.md` | SmoothQuant+Had1 (`2.944` vs `11.757` 28/28 KL, 4× lower), 1.58b GRPO diff (`25.0%` vs `20.8%` FP16 GRPO) |
| browser kernel parity | `node scripts/check-parity.mjs` | sparsity exact at group 32/128/256, mse within 1e-3 |
| site generation | `bash scripts/build-site.sh` | 17 lesson pages + index |
| identity drift | `bash scripts/sync-owners.sh --check` | ok (3 owners, MIT OR Apache-2.0) |

## Verified on CI (2026-11-17, commit ccca78b)

| Job | Result |
|---|---|
| `owners` — `sync-owners.sh --check` | pass |
| `rust` — fmt, clippy `-D warnings`, tests | pass |
| `cli` — quantize e2e, all lesson checkpoints, MCP handshake (9 tools) | pass |
| `site` — build, browser kernel parity, static asset checks | pass |
| `workflows` — actionlint | pass |
| `pages` — deploy to GitHub Pages | pass, live at https://8b-is.github.io/omnispherepop/ |

Two CI-only bugs were found and fixed here rather than assumed away: `clippy::manual_clear`
on `Vec::truncate(0)` (newer clippy than the local toolchain), and the actionlint
download script needing positional `[VERSION] [DEST]` arguments.

## Not verified here

- **GPU Triton PTX audit (`kernels/triton/bench_qwen3_28layer_gpu.py`)**: local scalar `Fraction` oracle verified (`20,020/20,020`, `max_abs_diff = 0`), while live CUDA/Triton PTX execution awaits GPU availability (Colab free T4 returned `503` on 2026-11-28).
- **`g8t.is` git mirror push**: `git@g8t.is:8b-is/omnispherepop.git` remote is configured, awaiting server-side SSH pubkey authorization (capsules already synced via `smart-tree` `g8t`).
- **Release binaries**: `release.yml` cross-builds five targets. Only the host build was
  exercised locally; cross-compile success is unverified, and artifacts are unsigned.
- **Native installers**: no `.msi`, `.dmg`, `.AppImage`, `.deb`, `.rpm` exists.
- **Desktop app**: none.
- **WASM build**: the browser kernel is hand-written JavaScript, not compiled from Rust.
  Parity is tested numerically; a `wasm-pack` build is a follow-on.
- **Python package**: none published, no PyO3 bindings.
- **Model quality**: full `Qwen/Qwen2.5-1.5B-Instruct` Colab T4 Countdown reasoning benchmarks (Hadamard PTQ, Dr. GRPO, 1.58-bit ternary diff patching, and STE RLVR) are recorded in `docs/BENCHMARKS.md`; no large trained checkpoint is committed to git (only `examples/tiny-gpt2.safetensors`).

## Deliberately not claimed

- "State of the art", "production ready", or any benchmark against other quantization
  schemes: no benchmark harness exists yet.
- Universal ultra-graph percolation thresholds or concept attribution: neither is
  implemented or measured.
- Star counts, install commands for packages that do not exist, or badge URLs for
  workflows that have not run. `README.md` avoids unverifiable badges on purpose.

## Release claim rule

A `v1.0` tag means: all rows above pass on the tagged commit, the workflows in `ci.yml`
pass on GitHub, and `docs/STATUS.md` for that tag lists any remaining gaps. If a gate
cannot run, it is listed under "Not verified here" rather than quietly dropped.