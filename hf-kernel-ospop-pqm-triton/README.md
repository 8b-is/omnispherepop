---
license: apache-2.0
tags:
  - kernels
  - triton
  - cuda
  - ternary
  - any-rate
  - pqm
  - zero-float
  - quantization
---

# `ospop-pqm-triton` — Zero-Float-PTX `p/q · 2^m` Any-Rate 1-Plane / 2-Plane Ternary Triton Kernels

A `torch-universal` / Triton Hugging Face Kernel Hub package providing **strictly zero-float-PTX** pure-integer **Any-Rate Progressive 1-Plane (`1.60 bpw`) / 2-Plane (`3.20 bpw`)** ternary matrix-vector/matrix-matrix kernels (`g = 64`) with exact rational scaling `p/q · 2^m` and round-to-nearest ties-to-even (RNE).

## Highlights

- **0 floating-point PTX instructions (`audit_ptx_zero_floats` verified):** Every intermediate stays strictly inside signed `int64` via a base-$2^{24}$ two-limb exact Euclidean division + RNE implementation handling `|acc| <= 2^37`, `1 <= p, q <= 2^31 - 1`, and `m in [-62, +31]`.
- **Single-file Any-Rate progressive inference (`arXiv:2611.34402`):** Store Plane 0 (`T_0`, `1.60 bpw`) + residual Plane 1 (`T_1 = quant(W - T_0)`, `+1.60 bpw = 3.20 bpw`) in one layer and dynamically toggle `active_planes=1` or `active_planes=2` at runtime with a single fused HBM read of `x_q16`.
- **Bit-exact cross-hardware determinism:** Verified `max_abs_diff = 0` against Python's arbitrary-precision `fractions.Fraction` across 20,000+ randomized + adversarial boundary cases and bit-exact with `ospop-core::pqm` in Rust (`#![forbid(unsafe_code)]`).
- **Companion Apple Silicon Metal package:** Pair with `base243-ternary-metal` (`8b-is/MLX-QUANT`) for zero-float `1.60 bpw` Base-243 + fused `WHT-128` inference on macOS MPS.

## Quickstart

```python
import torch
from ospop_pqm_triton import PqmAnyRateLinear

W = torch.randn(256, 512, dtype=torch.float32) * 0.1
layer = PqmAnyRateLinear.from_float(W, planes=2, group_size=64, fast=True)
if torch.cuda.is_available():
    layer = layer.cuda()

x_f = torch.randn(4, 512, device=layer.w0.device)
x_q16 = torch.round(x_f * 65536.0).to(torch.int64)

y_1p_q16 = layer(x_q16, active_planes=1)  # 1.60 bpw fast plane
y_2p_q16 = layer(x_q16, active_planes=2)  # 3.20 bpw fused residual plane
```

Source: https://github.com/8b-is/omnispherepop · Companion Apple Silicon Metal kernel: https://github.com/8b-is/MLX-QUANT
