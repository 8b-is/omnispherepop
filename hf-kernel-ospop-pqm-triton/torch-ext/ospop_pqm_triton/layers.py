"""PyTorch layers, fast quantizer, and CPU exact fallback for Zero-Float PQM Any-Rate 1/2-Plane Triton."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from ._pqm import (
    HAS_TRITON,
    float_to_pqm,
    pqm_exact_scale_rne_scalar_i64,
)

if HAS_TRITON:
    import triton

    from ._pqm import pqm_anyrate1_g64_kernel, pqm_anyrate2_g64_kernel


def quantize_weight_pqm_anyrate(
    weight_fp: torch.Tensor,
    planes: int = 2,
    group_size: int = 64,
    max_den: int = 65535,
) -> Dict[str, object]:
    """Exact rational continued-fraction `p/q * 2^m` 1-plane or 2-plane progressive ternary quantizer."""
    if planes not in (1, 2):
        raise ValueError(f"planes must be 1 or 2, got {planes}")
    W = weight_fp.detach().to(torch.float32).cpu()
    N, K = W.shape
    G = (K + group_size - 1) // group_size
    K_pad = G * group_size
    if K_pad != K:
        W = torch.nn.functional.pad(W, (0, K_pad - K))
    W_grp = W.view(N, G, group_size)

    res = W_grp.clone()
    out: Dict[str, object] = {"N": N, "K": K, "G": G, "planes": planes, "group_size": group_size}

    for pl in range(planes):
        gamma = res.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        trits = torch.clamp(torch.round(res / gamma), -1.0, 1.0).to(torch.int8)

        t_f = trits.to(torch.float32)
        denom = (t_f * t_f).sum(dim=-1)
        numer = (res * t_f).sum(dim=-1)
        alpha = torch.where(denom > 0, numer / denom.clamp_min(1.0), torch.zeros_like(denom)).clamp_min(0.0)

        p_arr = torch.zeros((N, G), dtype=torch.int32)
        q_arr = torch.ones((N, G), dtype=torch.int32)
        m_arr = torch.zeros((N, G), dtype=torch.int16)
        alpha_exact = torch.zeros((N, G), dtype=torch.float32)
        alpha_np = alpha.numpy()
        p_np, q_np, m_np, ae_np = p_arr.numpy(), q_arr.numpy(), m_arr.numpy(), alpha_exact.numpy()
        for i in range(N):
            for g in range(G):
                p, q, m = float_to_pqm(float(alpha_np[i, g]), max_den=max_den)
                p_np[i, g], q_np[i, g], m_np[i, g] = p, q, m
                ae_np[i, g] = (p / q) * (2.0**m) if p > 0 else 0.0

        res = res - t_f * alpha_exact.unsqueeze(-1)
        out[f"w{pl}"] = trits.view(N, K_pad)[:, :K].contiguous()
        out[f"p{pl}"] = p_arr.contiguous()
        out[f"q{pl}"] = q_arr.contiguous()
        out[f"m{pl}"] = m_arr.contiguous()

    return out


def quantize_weight_pqm_anyrate_fast(
    weight_fp: torch.Tensor,
    planes: int = 2,
    group_size: int = 64,
    q_base: int = 60060,
) -> Dict[str, object]:
    """Vectorized fast quantizer using highly composite q_base=60060 with exact gcd reduction."""
    if planes not in (1, 2):
        raise ValueError(f"planes must be 1 or 2, got {planes}")
    dev = weight_fp.device
    W = weight_fp.detach().to(torch.float32)
    N, K = W.shape
    G = (K + group_size - 1) // group_size
    K_pad = G * group_size
    if K_pad != K:
        W = torch.nn.functional.pad(W, (0, K_pad - K))
    W_grp = W.view(N, G, group_size)

    res = W_grp.clone()
    out: Dict[str, object] = {"N": N, "K": K, "G": G, "planes": planes, "group_size": group_size}

    for pl in range(planes):
        gamma = res.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        trits = torch.clamp(torch.round(res / gamma), -1.0, 1.0).to(torch.int8)

        t_f = trits.to(torch.float32)
        denom = (t_f * t_f).sum(dim=-1)
        numer = (res * t_f).sum(dim=-1)
        alpha = torch.where(denom > 0, numer / denom.clamp_min(1.0), torch.zeros_like(denom)).clamp_min(0.0)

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
            (p_arr.astype(np.float64) / q_arr.astype(np.float64)) * np.ldexp(1.0, m_exp.astype(np.int64)),
            0.0,
        ).astype(np.float32)
        alpha_exact = torch.from_numpy(alpha_exact_np).to(dev)

        res = res - t_f * alpha_exact.unsqueeze(-1)
        out[f"w{pl}"] = trits.view(N, K_pad)[:, :K].contiguous()
        out[f"p{pl}"] = torch.from_numpy(p_arr).to(dev).contiguous()
        out[f"q{pl}"] = torch.from_numpy(q_arr).to(dev).contiguous()
        out[f"m{pl}"] = torch.from_numpy(m_exp).to(dev).contiguous()

    return out


def _pqm_anyrate_cpu_reference(
    x_q16: torch.Tensor,
    w0: torch.Tensor,
    p0: torch.Tensor,
    q0: torch.Tensor,
    m0: torch.Tensor,
    w1: Optional[torch.Tensor] = None,
    p1: Optional[torch.Tensor] = None,
    q1: Optional[torch.Tensor] = None,
    m1: Optional[torch.Tensor] = None,
    group_size: int = 64,
) -> torch.Tensor:
    """Bit-exact pure-int64 CPU reference mirror of the zero-float Triton kernels."""
    dev = x_q16.device
    x_np = x_q16.detach().to(torch.int64).cpu().numpy()
    M, K = x_np.shape
    N = w0.shape[0]
    G = (K + group_size - 1) // group_size
    out = np.zeros((M, N), dtype=np.int64)

    planes = [(w0, p0, q0, m0)]
    if w1 is not None and p1 is not None and q1 is not None and m1 is not None:
        planes.append((w1, p1, q1, m1))

    for w_t, p_t, q_t, m_t in planes:
        w_np = w_t.detach().to(torch.int64).cpu().numpy()
        p_np = p_t.detach().to(torch.int64).cpu().numpy()
        q_np = q_t.detach().to(torch.int64).cpu().numpy()
        m_np = m_t.detach().to(torch.int64).cpu().numpy()
        for g in range(G):
            k0 = g * group_size
            k1 = min(K, k0 + group_size)
            dots = x_np[:, k0:k1] @ w_np[:, k0:k1].T  # [M, N] int64
            for mi in range(M):
                for ni in range(N):
                    out[mi, ni] += pqm_exact_scale_rne_scalar_i64(
                        int(dots[mi, ni]),
                        int(p_np[ni, g]),
                        int(q_np[ni, g]),
                        int(m_np[ni, g]),
                    )

    return torch.from_numpy(out).to(dev)


def pqm_anyrate_linear(
    x_q16: torch.Tensor,
    w0: torch.Tensor,
    p0: torch.Tensor,
    q0: torch.Tensor,
    m0: torch.Tensor,
    w1: Optional[torch.Tensor] = None,
    p1: Optional[torch.Tensor] = None,
    q1: Optional[torch.Tensor] = None,
    m1: Optional[torch.Tensor] = None,
    *,
    planes: Optional[int] = None,
    block_n: int = 32,
    group_size: int = 64,
) -> torch.Tensor:
    """Zero-float 1-plane (1.60 bpw) or fused 2-plane (3.20 bpw) PQM linear transform returning int64 Q16.16."""
    if x_q16.dtype != torch.int64 or x_q16.ndim != 2:
        raise ValueError("x_q16 must be a 2D int64 tensor of shape [M, K]")
    active_planes = planes if planes is not None else (2 if w1 is not None else 1)
    if active_planes not in (1, 2):
        raise ValueError(f"planes must be 1 or 2, got {active_planes}")
    if active_planes == 2 and (w1 is None or p1 is None or q1 is None or m1 is None):
        raise ValueError("planes=2 requires w1, p1, q1, m1 tensors")

    if HAS_TRITON and x_q16.is_cuda:
        M, K = x_q16.shape
        N = w0.shape[0]
        G = p0.shape[1]
        out = torch.empty((M, N), dtype=torch.int64, device=x_q16.device)
        grid = (M, triton.cdiv(N, block_n))
        if active_planes == 1:
            pqm_anyrate1_g64_kernel[grid](
                x_q16, w0, p0, q0, m0, out,
                M, N, K, G,
                x_q16.stride(0), x_q16.stride(1),
                w0.stride(0), w0.stride(1),
                p0.stride(0), p0.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_N=block_n, GROUP_SIZE=group_size,
            )
        else:
            pqm_anyrate2_g64_kernel[grid](
                x_q16, w0, p0, q0, m0, w1, p1, q1, m1, out,
                M, N, K, G,
                x_q16.stride(0), x_q16.stride(1),
                w0.stride(0), w0.stride(1),
                p0.stride(0), p0.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_N=block_n, GROUP_SIZE=group_size,
            )
        return out

    if active_planes == 1:
        return _pqm_anyrate_cpu_reference(x_q16, w0, p0, q0, m0, group_size=group_size)
    return _pqm_anyrate_cpu_reference(x_q16, w0, p0, q0, m0, w1, p1, q1, m1, group_size=group_size)


class PqmAnyRateLinear(nn.Module):
    """Drop-in Zero-Float Any-Rate Progressive 1-Plane (1.60 bpw) / 2-Plane (3.20 bpw) Linear Layer."""

    def __init__(self, out_features: int, in_features: int, planes: int = 2, group_size: int = 64):
        super().__init__()
        if planes not in (1, 2):
            raise ValueError(f"planes must be 1 or 2, got {planes}")
        self.out_features = out_features
        self.in_features = in_features
        self.planes = planes
        self.group_size = group_size
        groups = (in_features + group_size - 1) // group_size
        self.register_buffer("w0", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("p0", torch.zeros((out_features, groups), dtype=torch.int32))
        self.register_buffer("q0", torch.ones((out_features, groups), dtype=torch.int32))
        self.register_buffer("m0", torch.zeros((out_features, groups), dtype=torch.int16))
        if planes == 2:
            self.register_buffer("w1", torch.zeros((out_features, in_features), dtype=torch.int8))
            self.register_buffer("p1", torch.zeros((out_features, groups), dtype=torch.int32))
            self.register_buffer("q1", torch.ones((out_features, groups), dtype=torch.int32))
            self.register_buffer("m1", torch.zeros((out_features, groups), dtype=torch.int16))
        else:
            self.register_buffer("w1", None)
            self.register_buffer("p1", None)
            self.register_buffer("q1", None)
            self.register_buffer("m1", None)

    @classmethod
    def from_float(
        cls,
        weight: torch.Tensor,
        *,
        planes: int = 2,
        group_size: int = 64,
        fast: bool = True,
    ) -> "PqmAnyRateLinear":
        packed = (
            quantize_weight_pqm_anyrate_fast(weight, planes=planes, group_size=group_size)
            if fast
            else quantize_weight_pqm_anyrate(weight, planes=planes, group_size=group_size)
        )
        mod = cls(int(packed["N"]), int(packed["K"]), planes=planes, group_size=group_size)
        mod.w0.copy_(packed["w0"])
        mod.p0.copy_(packed["p0"])
        mod.q0.copy_(packed["q0"])
        mod.m0.copy_(packed["m0"])
        if planes == 2:
            mod.w1.copy_(packed["w1"])
            mod.p1.copy_(packed["p1"])
            mod.q1.copy_(packed["q1"])
            mod.m1.copy_(packed["m1"])
        return mod

    def forward(self, x_q16: torch.Tensor, *, active_planes: Optional[int] = None) -> torch.Tensor:
        use_planes = self.planes if active_planes is None else active_planes
        return pqm_anyrate_linear(
            x_q16,
            self.w0, self.p0, self.q0, self.m0,
            self.w1, self.p1, self.q1, self.m1,
            planes=use_planes,
            group_size=self.group_size,
        )
