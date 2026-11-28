# Usage guide

Every command here was run before being written down. `--json` is always available
and is the form to parse; the text output is for humans.

## ELI5 first

A neural network is a pile of numbers called weights. Each one is a volume knob:
turn it up and the network listens harder, turn it down and it shrugs.

Omnispherepop replaces most knobs with **light switches**. A switch is either bright
(`+1`), off (`0`), or dim (`−1`). Three settings instead of billions of tiny
positions. That is `{-1, 0, +1}`, and it costs 2 bits per weight instead of 32.

Two things make that work:

- **Per-group scale.** One number per 128 weights remembers how loud that block
  used to be, so the switches can still be turned up or down together.
- **Measurement.** Every command tells you what you lost — sparsity, packed bytes,
  and RMSE — because lossy compression you cannot measure is just corruption.

The rest of the project is bookkeeping that makes those switches trustworthy:
snapshots you can diff and reverse, ultra-graphs that say which blocks connect to
which, and lessons that check your work against real numbers.

## First run

```bash
cargo build --release -p ospop-cli -p ospop-mcp
./target/release/ospop inspect
```

No download, no account. The demo snapshot is generated deterministically, so your
numbers match CI's numbers.

## Quantize

```bash
ospop quantize --group-size 128
```

```
tensor layer.weight (ternary): 512 values in 4 groups
trits: 128 bytes vs 2048 float bytes (93.8% smaller, 95.0% with 5-trit packing)
sparsity 48.4%  mse 0.3496  scale range [1.5010, 1.8202]
```

Reading it: `sparsity` is the fraction of weights that became `0`. `mse` is the
mean squared error after reconstruction — lower is closer to the original.
`scale range` shows each group kept its own loudness.

Two calibrations, different questions:

```bash
ospop quantize --scheme ternary --group-size 32    # Δ = 0.7·mean|w| per group
ospop quantize --scheme qdelta --level 6           # ultra-graph A6P, fixed threshold
```

The first adapts to each group. The second is reproducible across tensors without
looking at the data. Both report the same fields, so compare them on one tensor.

## A real model file

```bash
ospop --file examples/tiny-gpt2.safetensors inspect
ospop --file examples/tiny-gpt2.safetensors --json quantize \
  --tensor transformer.h.0.attn.c_attn.weight --group-size 32
```

`--file` accepts safetensors (dense F32/F16/BF16) or an ospop snapshot. Unsupported
dtypes, overlapping tensor ranges, and non-finite values are refused with the
offending key — a half-loaded model is worse than an error.

## Lenses

One tensor, five questions:

```bash
ospop lens --view ternary             # which switch each weight became
ospop lens --view heatmap             # how loud each region is
ospop lens --view sparsity-histogram  # which groups collapsed to zero
ospop lens --view graph               # the ultra-graph of tensor blocks
ospop lens --view diff --eli5         # what a change would cost, and can it reverse
```

## Diff and prune

```bash
ospop diff --tensor layer.weight --scale 0.5
ospop prune --root layer.weight
```

Both prove reversibility: `diff` reports `round_trip_ok`, `prune` reports
`restore_ok`. A patch is bound to the base snapshot's identity, so applying it to
the wrong snapshot fails instead of corrupting one.

## Learn

```bash
ospop learn            # 17 lessons, 5 tracks
ospop learn wp.ternary
```

Each lesson runs a lab against a real tensor and verifies an observed checkpoint.
No quizzes. If a checkpoint fails, either the lesson is wrong or a kernel
regressed — both are bugs.

## Agents

```bash
ospop-mcp    # speak JSON-RPC over stdio
```

```bash
printf '%s\n' \
 '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
 '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ospop_quantize","arguments":{"tensor":"layer.weight"}}}' \
 | ospop-mcp
```

Nine tools: `ospop_load_demo`, `ospop_load_safetensors`, `ospop_inspect`,
`ospop_quantize`, `ospop_lens`, `ospop_prune`, `ospop_diff`, `ospop_explain`,
`ospop_learn`.

## Errors you will actually hit

| Message | Means | Fix |
|---|---|---|
| `unknown tensor X` | the name is not in the loaded snapshot | run `ospop inspect` |
| `no model loaded` | no `--file` and no session | pass `--file` or use `ospop-mcp`'s `ospop_load_demo` |
| `unsupported dtype Q4_0` | quantized block format, not dense | convert to F16/BF16 first |
| `shape [...] needs N bytes, range holds M` | header and payload disagree | the file is truncated or edited |
| `non-finite value in payload` | NaN/Inf in a float tensor | fix the checkpoint, do not sanitize silently |
| `patch base mismatch` | patch applied to the wrong snapshot | apply to the snapshot named in `base_id` |
| `sparsity 0.310 below required 0.400` | a lesson checkpoint failed | a kernel or lesson regressed; run `cargo test -p ospop-academy` |

## Development gates

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
bash scripts/sync-owners.sh --check
bash scripts/build-site.sh && node scripts/check-parity.mjs
```

`check-parity.mjs` is the important one: the browser kernel is a separate
implementation of the same rule, and it fails if the two ever disagree.