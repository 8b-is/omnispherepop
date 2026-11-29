"""Bit-exact oracle, progressive 2-plane MSE-drop, and PTX zero-float auditor tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

from ospop_pqm_triton import (  # noqa: E402
    HAS_TRITON,
    PqmAnyRateLinear,
    audit_ptx_zero_floats,
    run_local_scalar_oracle_self_test,
)


def test_scalar_rne_oracle_20k():
    res = run_local_scalar_oracle_self_test()
    assert res["pass"] is True
    assert res["max_abs_diff"] == 0
    assert res["cases_verified"] >= 15000


def test_ptx_auditor_catches_floats_and_passes_integer_ptx():
    clean_ptx = """
    .visible .entry pqm_anyrate2_g64_kernel() {
        ld.global.s64 %rd1, [%rd2];
        mul.lo.s64 %rd3, %rd1, %rd4;
        add.s64 %rd5, %rd3, %rd6;
        st.global.s64 [%rd7], %rd5;
        ret;
    }
    """
    dirty_ptx = """
    .visible .entry bad_kernel() {
        fma.rn.f32 %f1, %f2, %f3, %f4;
        ret;
    }
    """
    assert audit_ptx_zero_floats(clean_ptx)["zero_float_ptx"] is True
    dirty = audit_ptx_zero_floats(dirty_ptx)
    assert dirty["zero_float_ptx"] is False
    assert dirty["float_ptx_instructions"] == 1


def test_progressive_anyrate_layer_slashes_mse():
    torch.manual_seed(42)
    N, K = 16, 128
    W = torch.randn(N, K, dtype=torch.float32) * 0.2
    layer = PqmAnyRateLinear.from_float(W, planes=2, group_size=64, fast=True)

    x_f = torch.randn(4, K, dtype=torch.float32)
    x_q16 = torch.round(x_f * 65536.0).to(torch.int64)
    y_fp = x_f @ W.T

    y_1p = layer(x_q16, active_planes=1).to(torch.float32) / 65536.0
    y_2p = layer(x_q16, active_planes=2).to(torch.float32) / 65536.0

    mse_1p = torch.mean((y_fp - y_1p) ** 2).item()
    mse_2p = torch.mean((y_fp - y_2p) ** 2).item()
    assert mse_2p < mse_1p * 0.35, f"Expected 2-plane MSE ({mse_2p}) << 1-plane MSE ({mse_1p})"


def test_cuda_triton_matches_cpu_oracle_if_available():
    if not (HAS_TRITON and torch.cuda.is_available()):
        return
    torch.manual_seed(7)
    W = torch.randn(32, 128, dtype=torch.float32) * 0.25
    layer_cpu = PqmAnyRateLinear.from_float(W, planes=2, group_size=64, fast=True)
    layer_gpu = PqmAnyRateLinear.from_float(W, planes=2, group_size=64, fast=True).cuda()

    x_q16 = torch.randint(-65536, 65536, (2, 128), dtype=torch.int64)
    for pl in (1, 2):
        y_cpu = layer_cpu(x_q16, active_planes=pl)
        y_gpu = layer_gpu(x_q16.cuda(), active_planes=pl).cpu()
        assert torch.equal(y_cpu, y_gpu), f"Bit-exact mismatch on planes={pl}"


if __name__ == "__main__":
    test_scalar_rne_oracle_20k()
    test_ptx_auditor_catches_floats_and_passes_integer_ptx()
    test_progressive_anyrate_layer_slashes_mse()
    test_cuda_triton_matches_cpu_oracle_if_available()
    print("ALL_OSPOP_PQM_TRITON_TESTS_PASSED")
