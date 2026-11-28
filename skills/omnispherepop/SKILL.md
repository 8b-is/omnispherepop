---
name: omnispherepop
description: Weight programming for humans and agents — 1.58-bit ternary quantization, Any-Rate progressive planes, 1D/2D Walsh-Hadamard pre-rotation, RLVR/MARL trit-diff anatomy, JNSP stackable .ospop.safetensors deltas, Ablagent/DWMIP directional weight modification, and LoopKit ratchet/wiki graphs via ospop CLI and ospop-mcp (14 tools).
license: MIT OR Apache-2.0
---

# Omnispherepop (`ospop`) Agent Skill

Omnispherepop treats neural network weights as inspectable, diffable, reversible source code. Every surface (`ospop` CLI, `ospop-mcp` 14-tool stdio server, browser sandbox) executes the same zero-unsafe Rust `Program` / `Runtime::execute` kernel.

## Install

```bash
# One-liner (macOS / Linux)
curl -fsSL https://raw.githubusercontent.com/8b-is/omnispherepop/main/scripts/install.sh | sh

# Cargo (crates.io)
cargo install ospop-cli ospop-mcp

# Agent Skill (npx skills)
npx skills add 8b-is/omnispherepop
```

## MCP Server Wiring (`ospop-mcp`)

Add to Claude Code, OpenCode, Cursor, or any MCP client:

```json
{
  "mcpServers": {
    "omnispherepop": {
      "command": "ospop-mcp",
      "args": []
    }
  }
}
```

### 14 MCP Tools
`ospop_load_demo`, `ospop_load_safetensors`, `ospop_inspect`, `ospop_quantize`, `ospop_any_rate`, `ospop_trit_diff`, `ospop_pack_delta`, `ospop_dwm`, `ospop_loop`, `ospop_lens`, `ospop_prune`, `ospop_diff`, `ospop_explain`, `ospop_learn`.

## Harness → Loop → Graph Operating Rules

1. **Harness (Environment & Walls):** Never invent compression ratios or accuracy numbers. Run `ospop --json ...` or the matching `ospop_*` MCP tool and report exact measured fields (`sparsity`, `packed_bytes_packed5`, `mse`, `energy_retained`, `directional_attenuation`, `replay_ok`, `decision.status`).
2. **Loop (Evidence, Not Vibes):** Every weight edit produces a receipt. Use `ospop dwm --strict-gate` when evaluating release readiness — it fails closed (exit status `2`) unless external behavioral redlines exist.
3. **Graph (Composable Patches):** Stack orthogonal 1.58-bit `.ospop.safetensors` skill patches cleanly via `ospop apply-delta --tensor <name> --patch skill_a.ospop.safetensors --patch skill_b.ospop.safetensors`.

## Core Recipes

```bash
# 1. Inspect a real safetensors checkpoint
ospop --file model.safetensors inspect

# 2. 1.58-bit PTQ with 1D or 2D Walsh-Hadamard pre-rotation
ospop --file model.safetensors quantize --tensor layer14.o_proj.base --group-size 128 --hadamard
ospop --file model.safetensors quantize --tensor layer14.o_proj.base --group-size 128 --hadamard-2d 256

# 3. Audit RLVR / MARL trit-flips and pack a portable 1.58-bit delta patch (-88.4% vs FP16)
ospop --file ckpt.safetensors trit-diff --base layer14.o_proj.base --target layer14.o_proj.grpo
ospop --file ckpt.safetensors pack-delta --base layer14.o_proj.base --target layer14.o_proj.grpo --out math.ospop.safetensors

# 4. Stack multiple orthogonal 1.58-bit skill patches
ospop --file ckpt.safetensors apply-delta --tensor layer14.o_proj.base --patch math.ospop.safetensors --patch marl.ospop.safetensors

# 5. Evidence-first Directional Weight Modification (Ablagent / DWMIP) + 1.58b patch export
ospop --file model.safetensors dwm --tensor layer14.o_proj.base --rows 256 --alpha 0.6 --out dwm.ospop.safetensors
ospop --file model.safetensors dwm --tensor layer14.o_proj.base --rows 256 --alpha 0.6 --strict-gate

# 6. Autonomous LoopKit ratchet + Karpathy llm-wiki [[wiki-links]] experiment graph
ospop --file model.safetensors loop --goal quantize --tensor layer14.o_proj.base --wiki --wiki-out notes/layer14_quant.md
ospop --file model.safetensors loop --goal dwm --tensor layer14.o_proj.base --rows 256 --wiki --wiki-out notes/layer14_dwm.md
```
