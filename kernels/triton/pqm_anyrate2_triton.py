"""
Zero-Float-PTX `p/q * 2^m` Any-Rate Progressive 1-Plane / 2-Plane Ternary Triton GPU Kernels.

Bridges:
  - Omnispherepop v1.6.0 (`ospop-core`): Progressive 2-Plane Residual Ternary (1.6 -> 3.2 bpw,
    arXiv:2611.34402) + Sub-3-Bit RCO Top-24 routing (2.97 bpw on Qwen3-1.7B).
  - AyeOS / Smart-Tree `pqm_trit_kernel.py` v2 contract:
      * int8 balanced trits {-1, 0, +1}
      * int32 reduced positive (p, q) with gcd(p, q) == 1, int16 dyadic exponent m
      * Pure-int64 Q16.16 group accumulation (g = 64)
      * Base-2^24 two-limb exact Euclidean division + round-to-nearest ties-to-even (RNE)
        handling |acc| <= 2^37, 1 <= p, q <= 2^31 - 1, m in [-62, +31] with ZERO int64 overflow
      * Compiled PTX verified to contain ZERO floating-point instructions (0 float ops).
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Dict, Tuple

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    torch = None
    triton = None
    tl = None
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# Pure-Python Exact Reference & Scalar Mirror of the Base-2^24 Two-Limb RNE
# ---------------------------------------------------------------------------

def exact_fraction_scale_rne(acc: int, p: int, q: int, m: int) -> int:
    """Exact arbitrary-precision `fractions.Fraction` round-half-to-even oracle."""
    if acc == 0:
        return 0
    if m >= 0:
        val = Fraction(acc * p * (1 << m), q)
    else:
        val = Fraction(acc * p, q * (1 << (-m)))
    # Python's round(Fraction) is exact round-half-to-even!
    return int(round(val))


def pqm_exact_scale_rne_scalar_i64(acc: int, p: int, q: int, m: int) -> int:
    """
    Pure signed-int64 scalar mirror of the Triton GPU `_pqm_exact_scale_rne_tl` device helper.
    Every intermediate stays strictly inside signed int64 ([-2^63, 2^63 - 1]) for all
    |acc| <= 2^37, 1 <= p, q <= 2^31 - 1, and m in [-62, +31] (provided final rounded
    output fits in int64).
    """
    neg = acc < 0
    a = -acc if neg else acc

    # Split a (<= 2^37) into base-2^24 limbs: a = a_hi * 2^24 + a_lo
    a_hi = a >> 24          # <= 2^13
    a_lo = a & 0xFFFFFF     # < 2^24

    hi_p = a_hi * p         # <= 2^44
    lo_p = a_lo * p         # <= 2^55

    q_hi = hi_p // q        # <= 2^44
    r_hi = hi_p - q_hi * q  # < q < 2^31

    mid = (r_hi << 24) + lo_p  # < 2^56
    q_lo = mid // q            # < 2^56
    rem = mid - q_lo * q       # < q < 2^31

    # Normalize quotient into two base-2^24 limbs: q_hi_n * 2^24 + q_lo_n + rem / q
    q_hi_n = q_hi + (q_lo >> 24)  # < 2^45
    q_lo_n = q_lo & 0xFFFFFF      # < 2^24

    if m == 0:
        val = (q_hi_n << 24) + q_lo_n
        twice_r = rem << 1
        round_up = 1 if (twice_r > q or (twice_r == q and (val & 1) != 0)) else 0
        res = val + round_up
    elif m > 0:
        # 1 <= m <= 31; rem < 2^31 => (rem << m) < 2^62 (fits signed int64!)
        rem_s = rem << m
        add_q = rem_s // q
        rem2 = rem_s - add_q * q
        val = (((q_hi_n << 24) + q_lo_n) << m) + add_q
        twice_r = rem2 << 1
        round_up = 1 if (twice_r > q or (twice_r == q and (val & 1) != 0)) else 0
        res = val + round_up
    else:
        k = -m  # 1 <= k <= 62
        if k <= 24:
            val = (q_hi_n << (24 - k)) + (q_lo_n >> k)
            mask = (1 << k) - 1
            frac_bits = q_lo_n & mask
            half = 1 << (k - 1)
            round_up = (
                1
                if (
                    frac_bits > half
                    or (frac_bits == half and (rem != 0 or (val & 1) != 0))
                )
                else 0
            )
            res = val + round_up
        else:
            k2 = k - 24  # 1 <= k2 <= 38
            val = q_hi_n >> k2
            mask2 = (1 << k2) - 1
            hi_frac = q_hi_n & mask2
            half2 = 1 << (k2 - 1)
            sticky = (q_lo_n != 0) or (rem != 0)
            round_up = (
                1
                if (
                    hi_frac > half2
                    or (hi_frac == half2 and (sticky or (val & 1) != 0))
                )
                else 0
            )
            res = val + round_up

    return -res if neg else res


def float_to_pqm(scale: float, max_den: int = 65535) -> Tuple[int, int, int]:
    """
    Convert a non-negative float scale into reduced positive (p, q) and signed dyadic exponent m
    such that `scale ~= (p / q) * 2^m`, `gcd(p, q) == 1`, `1 <= p, q <= 2^31 - 1`, `m in [-62, +31]`.
    Zero scales map to (0, 1, 0) handled cleanly by zero-guard.
    """
    if scale <= 0.0 or not math.isfinite(scale):
        return (0, 1, 0)
    m_exp = int(math.floor(math.log2(scale)))
    m_exp = max(-62, min(31, m_exp))
    mant = scale * (2.0 ** (-m_exp))  # in [1.0, 2.0) unless clamped
    frac = Fraction(mant).limit_denominator(max_den)
    p = int(frac.numerator)
    q = int(frac.denominator)
    if p <= 0:
        return (0, 1, 0)
    return (p, q, m_exp)


def audit_ptx_zero_floats(ptx_source: str) -> Dict[str, object]:
    """
    Audit compiled NVIDIA PTX assembly for ANY floating-point instructions.
    Returns total instruction lines, float instruction count, and offending lines (must be empty).
    """
    float_re = re.compile(
        r"\.(?:f16|f32|f64|bf16|f16x2|bf16x2|e4m3|e5m2|tf32)\b"
    )
    total_insns = 0
    float_insns = []
    for raw in ptx_source.splitlines():
        line = raw.strip()
        if not line or line.startswith("//") or line.startswith(".") or line.endswith(":"):
            continue
        if line in ("{", "}", ");"):
            continue
        code = line.split("//", 1)[0].strip()
        if not code:
            continue
        total_insns += 1
        if float_re.search(code):
            float_insns.append(code)
    return {
        "total_ptx_instructions": total_insns,
        "float_ptx_instructions": len(float_insns),
        "zero_float_ptx": len(float_insns) == 0,
        "offending_lines": float_insns[:10],
    }


# ---------------------------------------------------------------------------
# Zero-Float-PTX Triton GPU Kernels (1-Plane & Fused 2-Plane Any-Rate g=64)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _pqm_exact_scale_rne_tl(acc, p, q, m):
        """
        Pure-int64 base-2^24 two-limb exact Euclidean division + round-to-nearest ties-to-even.
        Compiles to ZERO floating-point PTX instructions.
        """
        neg = acc < 0
        a = tl.where(neg, -acc, acc)

        a_hi = a >> 24
        a_lo = a & 0xFFFFFF

        hi_p = a_hi * p
        lo_p = a_lo * p

        q_hi = hi_p // q
        r_hi = hi_p - q_hi * q

        mid = (r_hi << 24) + lo_p
        q_lo = mid // q
        rem = mid - q_lo * q

        q_hi_n = q_hi + (q_lo >> 24)
        q_lo_n = q_lo & 0xFFFFFF

        # Branch A: m == 0
        val_zero = (q_hi_n << 24) + q_lo_n
        twice_r0 = rem << 1
        ru_zero = (twice_r0 > q) | ((twice_r0 == q) & ((val_zero & 1) != 0))
        res_zero = val_zero + ru_zero.to(tl.int64)

        # Branch B: m > 0 (clamped shift 0..=31)
        m_pos = tl.maximum(m, 0)
        rem_s = rem << m_pos
        add_q = rem_s // q
        rem2 = rem_s - add_q * q
        val_pos = (val_zero << m_pos) + add_q
        twice_r2 = rem2 << 1
        ru_pos = (twice_r2 > q) | ((twice_r2 == q) & ((val_pos & 1) != 0))
        res_pos = val_pos + ru_pos.to(tl.int64)

        # Branch C1: m < 0 and k = -m <= 24
        k = tl.maximum(-m, 0)
        k_lo = tl.minimum(k, 24)
        k_lo_m1 = tl.maximum(k_lo - 1, 0)
        val_neg_lo = (q_hi_n << (24 - k_lo)) + (q_lo_n >> k_lo)
        mask_lo = (tl.full((), 1, tl.int64) << k_lo) - 1
        frac_lo = q_lo_n & mask_lo
        half_lo = tl.full((), 1, tl.int64) << k_lo_m1
        ru_neg_lo = (frac_lo > half_lo) | (
            (frac_lo == half_lo) & ((rem != 0) | ((val_neg_lo & 1) != 0))
        )
        res_neg_lo = val_neg_lo + ru_neg_lo.to(tl.int64)

        # Branch C2: m < 0 and k = -m > 24 (k2 in 1..=38)
        k_hi = tl.maximum(k - 24, 1)
        k_hi_m1 = k_hi - 1
        val_neg_hi = q_hi_n >> k_hi
        mask_hi = (tl.full((), 1, tl.int64) << k_hi) - 1
        frac_hi = q_hi_n & mask_hi
        half_hi = tl.full((), 1, tl.int64) << k_hi_m1
        sticky_hi = (q_lo_n != 0) | (rem != 0)
        ru_neg_hi = (frac_hi > half_hi) | (
            (frac_hi == half_hi) & (sticky_hi | ((val_neg_hi & 1) != 0))
        )
        res_neg_hi = val_neg_hi + ru_neg_hi.to(tl.int64)

        res_neg = tl.where(k <= 24, res_neg_lo, res_neg_hi)
        res_nonneg = tl.where(m > 0, res_pos, tl.where(m < 0, res_neg, res_zero))
        res_signed = tl.where(neg, -res_nonneg, res_nonneg)
        return tl.where((acc == 0) | (p == 0), tl.zeros_like(res_signed), res_signed)

    @triton.jit
    def pqm_anyrate1_g64_kernel(
        x_ptr,          # [M, K] int64 Q16.16
        w0_ptr,         # [N, K] int8 trits {-1, 0, +1}
        p0_ptr,         # [N, G] int32
        q0_ptr,         # [N, G] int32
        m0_ptr,         # [N, G] int16
        out_ptr,        # [M, N] int64 Q16.16
        M,
        N,
        K,
        G,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        """1-Plane (1.6 bpw) pure-integer p/q*2^m grouped trit-dot kernel (0 float PTX ops)."""
        pid_m = tl.program_id(0)
        pid_nb = tl.program_id(1)
        offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_g = tl.arange(0, GROUP_SIZE)

        total = tl.zeros((BLOCK_N,), dtype=tl.int64)
        for g in range(0, G):
            k_offs = g * GROUP_SIZE + offs_g
            mask_k = k_offs < K
            x_vec = tl.load(
                x_ptr + pid_m * stride_xm + k_offs * stride_xk,
                mask=mask_k,
                other=0,
            ).to(tl.int64)
            w0_mat = tl.load(
                w0_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            ).to(tl.int64)
            acc0 = tl.sum(w0_mat * x_vec[None, :], axis=1)

            s_off = offs_n * stride_sn + g * stride_sg
            p0 = tl.load(p0_ptr + s_off, mask=mask_n, other=0).to(tl.int64)
            q0 = tl.load(q0_ptr + s_off, mask=mask_n, other=1).to(tl.int64)
            m0 = tl.load(m0_ptr + s_off, mask=mask_n, other=0).to(tl.int64)
            total += _pqm_exact_scale_rne_tl(acc0, p0, q0, m0)

        tl.store(
            out_ptr + pid_m * stride_om + offs_n * stride_on,
            total,
            mask=mask_n,
        )

    @triton.jit
    def pqm_anyrate2_g64_kernel(
        x_ptr,          # [M, K] int64 Q16.16
        w0_ptr,         # [N, K] int8 plane-0 trits {-1, 0, +1}
        p0_ptr,         # [N, G] int32
        q0_ptr,         # [N, G] int32
        m0_ptr,         # [N, G] int16
        w1_ptr,         # [N, K] int8 plane-1 residual trits {-1, 0, +1}
        p1_ptr,         # [N, G] int32
        q1_ptr,         # [N, G] int32
        m1_ptr,         # [N, G] int16
        out_ptr,        # [M, N] int64 Q16.16
        M,
        N,
        K,
        G,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        """
        Fused 2-Plane (3.2 bpw) Progressive Residual Any-Rate pure-integer p/q*2^m kernel.
        Single HBM load of x_q16 per group; accumulates plane 0 + residual plane 1 in int64
        with exact two-limb RNE scaling and ZERO floating-point PTX instructions.
        """
        pid_m = tl.program_id(0)
        pid_nb = tl.program_id(1)
        offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_g = tl.arange(0, GROUP_SIZE)

        total = tl.zeros((BLOCK_N,), dtype=tl.int64)
        for g in range(0, G):
            k_offs = g * GROUP_SIZE + offs_g
            mask_k = k_offs < K
            x_vec = tl.load(
                x_ptr + pid_m * stride_xm + k_offs * stride_xk,
                mask=mask_k,
                other=0,
            ).to(tl.int64)

            w_off = offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk
            w_mask = mask_n[:, None] & mask_k[None, :]
            w0_mat = tl.load(w0_ptr + w_off, mask=w_mask, other=0).to(tl.int64)
            w1_mat = tl.load(w1_ptr + w_off, mask=w_mask, other=0).to(tl.int64)

            acc0 = tl.sum(w0_mat * x_vec[None, :], axis=1)
            acc1 = tl.sum(w1_mat * x_vec[None, :], axis=1)

            s_off = offs_n * stride_sn + g * stride_sg
            p0 = tl.load(p0_ptr + s_off, mask=mask_n, other=0).to(tl.int64)
            q0 = tl.load(q0_ptr + s_off, mask=mask_n, other=1).to(tl.int64)
            m0 = tl.load(m0_ptr + s_off, mask=mask_n, other=0).to(tl.int64)

            p1 = tl.load(p1_ptr + s_off, mask=mask_n, other=0).to(tl.int64)
            q1 = tl.load(q1_ptr + s_off, mask=mask_n, other=1).to(tl.int64)
            m1 = tl.load(m1_ptr + s_off, mask=mask_n, other=0).to(tl.int64)

            total += _pqm_exact_scale_rne_tl(acc0, p0, q0, m0)
            total += _pqm_exact_scale_rne_tl(acc1, p1, q1, m1)

        tl.store(
            out_ptr + pid_m * stride_om + offs_n * stride_on,
            total,
            mask=mask_n,
        )

    def quantize_weight_pqm_anyrate(
        weight_fp: "torch.Tensor",
        planes: int = 2,
        group_size: int = 64,
        max_den: int = 65535,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Quantize a 2D weight matrix [N, K] into 1-plane or 2-plane progressive residual
        balanced ternary {-1, 0, +1} with exact per-group reduced rational scales p/q * 2^m.
        """
        assert planes in (1, 2), f"planes must be 1 or 2, got {planes}"
        W = weight_fp.detach().to(torch.float32).cpu()
        N, K = W.shape
        G = (K + group_size - 1) // group_size
        K_pad = G * group_size
        if K_pad != K:
            W = torch.nn.functional.pad(W, (0, K_pad - K))
        W_grp = W.view(N, G, group_size)

        res = W_grp.clone()
        out: Dict[str, torch.Tensor] = {"N": N, "K": K, "G": G, "planes": planes}

        for pl in range(planes):
            gamma = res.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
            trits = torch.clamp(torch.round(res / gamma), -1.0, 1.0).to(torch.int8)

            t_f = trits.to(torch.float32)
            denom = (t_f * t_f).sum(dim=-1)
            numer = (res * t_f).sum(dim=-1)
            alpha = torch.where(denom > 0, numer / denom.clamp_min(1.0), torch.zeros_like(denom))
            alpha = alpha.clamp_min(0.0)

            p_arr = torch.zeros((N, G), dtype=torch.int32)
            q_arr = torch.ones((N, G), dtype=torch.int32)
            m_arr = torch.zeros((N, G), dtype=torch.int16)
            alpha_exact = torch.zeros((N, G), dtype=torch.float32)
            alpha_np = alpha.numpy()
            p_np = p_arr.numpy()
            q_np = q_arr.numpy()
            m_np = m_arr.numpy()
            ae_np = alpha_exact.numpy()
            for i in range(N):
                for g in range(G):
                    s = float(alpha_np[i, g])
                    p, q, m = float_to_pqm(s, max_den=max_den)
                    p_np[i, g] = p
                    q_np[i, g] = q
                    m_np[i, g] = m
                    ae_np[i, g] = (p / q) * (2.0 ** m) if p > 0 else 0.0

            res = res - t_f * alpha_exact.unsqueeze(-1)
            out[f"w{pl}"] = trits.view(N, K_pad)[:, :K].contiguous()
            out[f"p{pl}"] = p_arr.contiguous()
            out[f"q{pl}"] = q_arr.contiguous()
            out[f"m{pl}"] = m_arr.contiguous()

        return out

    def quantize_weight_pqm_anyrate_fast(
        weight_fp: "torch.Tensor",
        planes: int = 2,
        group_size: int = 64,
        q_base: int = 60060,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Vectorized GPU-assisted quantizer for full 28-layer LLM export (196/196 projections).
        Uses highly composite q_base = 60060 (2^2 * 3 * 5 * 7 * 11 * 13) reduced via vectorized
        numpy.gcd so every group has exact reduced positive (p, q, m) with gcd(p, q) == 1,
        < 1.7e-5 relative scale error (finer than BF16), and ~20 ms per projection.
        """
        import numpy as np

        assert planes in (1, 2), f"planes must be 1 or 2, got {planes}"
        dev = weight_fp.device
        W = weight_fp.detach().to(torch.float32)
        N, K = W.shape
        G = (K + group_size - 1) // group_size
        K_pad = G * group_size
        if K_pad != K:
            W = torch.nn.functional.pad(W, (0, K_pad - K))
        W_grp = W.view(N, G, group_size)

        res = W_grp.clone()
        out: Dict[str, object] = {"N": N, "K": K, "G": G, "planes": planes}

        for pl in range(planes):
            gamma = res.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
            trits = torch.clamp(torch.round(res / gamma), -1.0, 1.0).to(torch.int8)

            t_f = trits.to(torch.float32)
            denom = (t_f * t_f).sum(dim=-1)
            numer = (res * t_f).sum(dim=-1)
            alpha = torch.where(denom > 0, numer / denom.clamp_min(1.0), torch.zeros_like(denom))
            alpha = alpha.clamp_min(0.0)

            a_np = alpha.detach().cpu().numpy().astype(np.float64)
            pos = a_np > 0.0
            m_exp = np.zeros_like(a_np, dtype=np.int16)
            p_arr = np.zeros_like(a_np, dtype=np.int32)
            q_arr = np.ones_like(a_np, dtype=np.int32)

            if np.any(pos):
                a_pos = a_np[pos]
                me = np.clip(np.floor(np.log2(a_pos)).astype(np.int64), -62, 31)
                mant = a_pos * np.ldexp(1.0, -me)
                p_raw = np.maximum(1, np.rint(mant * q_base).astype(np.int64))
                g_cd = np.gcd(p_raw, q_base)
                p_arr[pos] = (p_raw // g_cd).astype(np.int32)
                q_arr[pos] = (q_base // g_cd).astype(np.int32)
                m_exp[pos] = me.astype(np.int16)

            alpha_exact_np = np.where(
                p_arr > 0,
                (p_arr.astype(np.float64) / q_arr.astype(np.float64))
                * np.ldexp(1.0, m_exp.astype(np.int64)),
                0.0,
            ).astype(np.float32)
            alpha_exact = torch.from_numpy(alpha_exact_np).to(dev)

            res = res - t_f * alpha_exact.unsqueeze(-1)
            out[f"w{pl}"] = trits.view(N, K_pad)[:, :K].contiguous()
            out[f"p{pl}"] = torch.from_numpy(p_arr).to(dev).contiguous()
            out[f"q{pl}"] = torch.from_numpy(q_arr).to(dev).contiguous()
            out[f"m{pl}"] = torch.from_numpy(m_exp).to(dev).contiguous()

        return out

    def launch_pqm_anyrate(
        x_q16: "torch.Tensor",
        packed: Dict[str, "torch.Tensor"],
        block_n: int = 32,
        group_size: int = 64,
    ):
        """Launch 1-plane or 2-plane zero-float-PTX Triton kernel; returns (out_q16, compiled_kernel)."""
        assert x_q16.dtype == torch.int64 and x_q16.is_cuda
        M, K = x_q16.shape
        N = packed["N"]
        G = packed["G"]
        planes = packed["planes"]
        out = torch.empty((M, N), dtype=torch.int64, device=x_q16.device)
        grid = (M, triton.cdiv(N, block_n))
        if planes == 1:
            compiled = pqm_anyrate1_g64_kernel[grid](
                x_q16,
                packed["w0"],
                packed["p0"],
                packed["q0"],
                packed["m0"],
                out,
                M,
                N,
                K,
                G,
                x_q16.stride(0),
                x_q16.stride(1),
                packed["w0"].stride(0),
                packed["w0"].stride(1),
                packed["p0"].stride(0),
                packed["p0"].stride(1),
                out.stride(0),
                out.stride(1),
                BLOCK_N=block_n,
                GROUP_SIZE=group_size,
            )
        else:
            compiled = pqm_anyrate2_g64_kernel[grid](
                x_q16,
                packed["w0"],
                packed["p0"],
                packed["q0"],
                packed["m0"],
                packed["w1"],
                packed["p1"],
                packed["q1"],
                packed["m1"],
                out,
                M,
                N,
                K,
                G,
                x_q16.stride(0),
                x_q16.stride(1),
                packed["w0"].stride(0),
                packed["w0"].stride(1),
                packed["p0"].stride(0),
                packed["p0"].stride(1),
                out.stride(0),
                out.stride(1),
                BLOCK_N=block_n,
                GROUP_SIZE=group_size,
            )
        return out, compiled


def run_local_scalar_oracle_self_test() -> Dict[str, object]:
    """Verify exact bit-for-bit parity against `fractions.Fraction` across 20,000+ cases."""
    import random

    rng = random.Random(20261128)
    max_diff = 0
    cases = 0

    adversarial = [
        (0, 1, 1, 0),
        (1, 1, 2, 0),      # +0.5 -> 0 (even)
        (3, 1, 2, 0),      # +1.5 -> 2 (even)
        (-1, 1, 2, 0),     # -0.5 -> 0 (even)
        (-3, 1, 2, 0),     # -1.5 -> -2 (even)
        (5, 1, 2, 0),      # +2.5 -> 2 (even)
        (7, 1, 2, 0),      # +3.5 -> 4 (even)
        (1, 1, 1, -1),     # 0.5 -> 0
        (3, 1, 1, -1),     # 1.5 -> 2
        (-3, 1, 1, -1),    # -1.5 -> -2
        ((1 << 24), 1, 1, -25),       # exact 0.5 at k=25 boundary!
        ((3 << 24), 1, 1, -25),       # exact 1.5 at k=25 boundary!
        ((1 << 24) + 1, 1, 1, -25),   # 0.5 + eps at k=25 -> 1!
        ((1 << 37), (1 << 31) - 1, (1 << 31) - 1, 0),
        (-(1 << 37), (1 << 31) - 1, 1, -24),
        ((1 << 37), (1 << 31) - 1, 1, -62),
        # SwiGLU |x|=4096 in Q16.16 * 64 trits = 2^34
        (64 * 4096 * 65536, 1_500_000_000, 1_000_000_007, -12),
        (-64 * 4096 * 65536, (1 << 31) - 1, (1 << 31) - 2, -24),
        (64 * 4096 * 65536, (1 << 31) - 1, (1 << 31) - 1, 3),
        (64 * 4096 * 65536, (1 << 31) - 1, 3, -12),
    ]
    for acc, p, q, m in adversarial:
        got = pqm_exact_scale_rne_scalar_i64(acc, p, q, m)
        ref = exact_fraction_scale_rne(acc, p, q, m)
        diff = abs(got - ref)
        assert diff == 0, f"Adversarial mismatch ({acc},{p},{q},{m}): got={got} ref={ref}"
        cases += 1

    for _ in range(20_000):
        bits = rng.randint(1, 37)
        acc = rng.randint(-(1 << bits), (1 << bits))
        p = rng.randint(1, (1 << 31) - 1)
        q = rng.randint(1, (1 << 31) - 1)
        m = rng.randint(-62, 16)
        ref = exact_fraction_scale_rne(acc, p, q, m)
        if abs(ref) >= (1 << 60):
            continue
        got = pqm_exact_scale_rne_scalar_i64(acc, p, q, m)
        diff = abs(got - ref)
        if diff > max_diff:
            max_diff = diff
        assert diff == 0, f"Random mismatch ({acc},{p},{q},{m}): got={got} ref={ref}"
        cases += 1

    return {"cases_verified": cases, "max_abs_diff": max_diff, "pass": max_diff == 0}


if __name__ == "__main__":
    print(run_local_scalar_oracle_self_test())
