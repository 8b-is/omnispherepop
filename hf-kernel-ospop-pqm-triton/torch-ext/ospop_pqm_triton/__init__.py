"""Zero-float-PTX `p/q * 2^m` Any-Rate Progressive 1-Plane / 2-Plane Ternary Triton GPU Kernels.

Part of the 8b-is / omnispherepop & MLX-QUANT ecosystem:
- 1-plane (1.60 bpw) and fused 2-plane residual (3.20 bpw) balanced ternary {-1, 0, +1}
- Per-group (g=64) exact reduced rational scales p/q * 2^m with gcd(p, q) == 1
- Base-2^24 two-limb exact Euclidean division + round-to-nearest ties-to-even (RNE)
- Compiled NVIDIA PTX verified to contain ZERO floating-point instructions (0 float ops)
"""

from __future__ import annotations

from . import layers
from ._pqm import (
    HAS_TRITON,
    audit_ptx_zero_floats,
    exact_fraction_scale_rne,
    float_to_pqm,
    pqm_exact_scale_rne_scalar_i64,
    run_local_scalar_oracle_self_test,
)
from .layers import (
    PqmAnyRateLinear,
    pqm_anyrate_linear,
    quantize_weight_pqm_anyrate,
    quantize_weight_pqm_anyrate_fast,
)

__all__ = [
    "HAS_TRITON",
    "layers",
    "PqmAnyRateLinear",
    "pqm_anyrate_linear",
    "quantize_weight_pqm_anyrate",
    "quantize_weight_pqm_anyrate_fast",
    "exact_fraction_scale_rne",
    "pqm_exact_scale_rne_scalar_i64",
    "float_to_pqm",
    "audit_ptx_zero_floats",
    "run_local_scalar_oracle_self_test",
]
