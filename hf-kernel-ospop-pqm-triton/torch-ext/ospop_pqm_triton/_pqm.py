"""Core zero-float-PTX `p/q * 2^m` Any-Rate 1-Plane / 2-Plane Triton GPU kernels & exact int64 oracle."""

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


def exact_fraction_scale_rne(acc: int, p: int, q: int, m: int) -> int:
    """Exact arbitrary-precision `fractions.Fraction` round-half-to-even oracle."""
    if acc == 0 or p == 0:
        return 0
    if m >= 0:
        val = Fraction(acc * p * (1 << m), q)
    else:
        val = Fraction(acc * p, q * (1 << (-m)))
    return int(round(val))


def pqm_exact_scale_rne_scalar_i64(acc: int, p: int, q: int, m: int) -> int:
    """Pure signed-int64 scalar mirror of `_pqm_exact_scale_rne_tl` (zero overflow for |acc| <= 2^37)."""
    if acc == 0 or p == 0:
        return 0
    neg = acc < 0
    a = -acc if neg else acc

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

    if m == 0:
        val = (q_hi_n << 24) + q_lo_n
        twice_r = rem << 1
        round_up = 1 if (twice_r > q or (twice_r == q and (val & 1) != 0)) else 0
        res = val + round_up
    elif m > 0:
        rem_s = rem << m
        add_q = rem_s // q
        rem2 = rem_s - add_q * q
        val = (((q_hi_n << 24) + q_lo_n) << m) + add_q
        twice_r = rem2 << 1
        round_up = 1 if (twice_r > q or (twice_r == q and (val & 1) != 0)) else 0
        res = val + round_up
    else:
        k = -m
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
            k2 = k - 24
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
    """Convert non-negative float scale into reduced positive (p, q) and dyadic exponent m."""
    if scale <= 0.0 or not math.isfinite(scale):
        return (0, 1, 0)
    m_exp = max(-62, min(31, int(math.floor(math.log2(scale)))))
    mant = scale * (2.0 ** (-m_exp))
    frac = Fraction(mant).limit_denominator(max_den)
    p, q = int(frac.numerator), int(frac.denominator)
    if p <= 0:
        return (0, 1, 0)
    return (p, q, m_exp)


def audit_ptx_zero_floats(ptx_source: str) -> Dict[str, object]:
    """Audit compiled NVIDIA PTX assembly for any floating-point instructions."""
    float_re = re.compile(r"\.(?:f16|f32|f64|bf16|f16x2|bf16x2|e4m3|e5m2|tf32)\b")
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


if HAS_TRITON:

    @triton.jit
    def _pqm_exact_scale_rne_tl(acc, p, q, m):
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

        val_zero = (q_hi_n << 24) + q_lo_n
        twice_r0 = rem << 1
        ru_zero = (twice_r0 > q) | ((twice_r0 == q) & ((val_zero & 1) != 0))
        res_zero = val_zero + ru_zero.to(tl.int64)

        m_pos = tl.maximum(m, 0)
        rem_s = rem << m_pos
        add_q = rem_s // q
        rem2 = rem_s - add_q * q
        val_pos = (val_zero << m_pos) + add_q
        twice_r2 = rem2 << 1
        ru_pos = (twice_r2 > q) | ((twice_r2 == q) & ((val_pos & 1) != 0))
        res_pos = val_pos + ru_pos.to(tl.int64)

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
        x_ptr, w0_ptr, p0_ptr, q0_ptr, m0_ptr, out_ptr,
        M, N, K, G,
        stride_xm, stride_xk, stride_wn, stride_wk, stride_sn, stride_sg, stride_om, stride_on,
        BLOCK_N: tl.constexpr, GROUP_SIZE: tl.constexpr,
    ):
        """1-Plane (1.60 bpw) pure-integer p/q*2^m grouped trit-dot kernel (0 float PTX ops)."""
        pid_m = tl.program_id(0)
        pid_nb = tl.program_id(1)
        offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_g = tl.arange(0, GROUP_SIZE)

        total = tl.zeros((BLOCK_N,), dtype=tl.int64)
        for g in range(0, G):
            k_offs = g * GROUP_SIZE + offs_g
            mask_k = k_offs < K
            x_vec = tl.load(x_ptr + pid_m * stride_xm + k_offs * stride_xk, mask=mask_k, other=0).to(tl.int64)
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

        tl.store(out_ptr + pid_m * stride_om + offs_n * stride_on, total, mask=mask_n)

    @triton.jit
    def pqm_anyrate2_g64_kernel(
        x_ptr, w0_ptr, p0_ptr, q0_ptr, m0_ptr, w1_ptr, p1_ptr, q1_ptr, m1_ptr, out_ptr,
        M, N, K, G,
        stride_xm, stride_xk, stride_wn, stride_wk, stride_sn, stride_sg, stride_om, stride_on,
        BLOCK_N: tl.constexpr, GROUP_SIZE: tl.constexpr,
    ):
        """Fused 2-Plane (3.20 bpw) Progressive Residual Any-Rate pure-integer p/q*2^m kernel (0 float PTX ops)."""
        pid_m = tl.program_id(0)
        pid_nb = tl.program_id(1)
        offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_g = tl.arange(0, GROUP_SIZE)

        total = tl.zeros((BLOCK_N,), dtype=tl.int64)
        for g in range(0, G):
            k_offs = g * GROUP_SIZE + offs_g
            mask_k = k_offs < K
            x_vec = tl.load(x_ptr + pid_m * stride_xm + k_offs * stride_xk, mask=mask_k, other=0).to(tl.int64)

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

        tl.store(out_ptr + pid_m * stride_om + offs_n * stride_on, total, mask=mask_n)


def run_local_scalar_oracle_self_test() -> Dict[str, object]:
    """Verify exact bit-for-bit parity against `fractions.Fraction` across 20,000+ cases."""
    import random

    rng = random.Random(20261128)
    max_diff = 0
    cases = 0

    adversarial = [
        (0, 1, 1, 0),
        (1, 1, 2, 0),
        (3, 1, 2, 0),
        (-1, 1, 2, 0),
        (-3, 1, 2, 0),
        (5, 1, 2, 0),
        (7, 1, 2, 0),
        (1, 1, 1, -1),
        (3, 1, 1, -1),
        (-3, 1, 1, -1),
        ((1 << 24), 1, 1, -25),
        ((3 << 24), 1, 1, -25),
        ((1 << 24) + 1, 1, 1, -25),
        ((1 << 37), (1 << 31) - 1, (1 << 31) - 1, 0),
        (-(1 << 37), (1 << 31) - 1, 1, -24),
        ((1 << 37), (1 << 31) - 1, 1, -62),
        (64 * 4096 * 65536, 1_500_000_000, 1_000_000_007, -12),
        (-64 * 4096 * 65536, (1 << 31) - 1, (1 << 31) - 2, -24),
        (64 * 4096 * 65536, (1 << 31) - 1, (1 << 31) - 1, 3),
        (64 * 4096 * 65536, (1 << 31) - 1, 3, -12),
    ]
    for acc, p, q, m in adversarial:
        got = pqm_exact_scale_rne_scalar_i64(acc, p, q, m)
        ref = exact_fraction_scale_rne(acc, p, q, m)
        assert got == ref, f"Adversarial mismatch ({acc},{p},{q},{m}): got={got} ref={ref}"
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
