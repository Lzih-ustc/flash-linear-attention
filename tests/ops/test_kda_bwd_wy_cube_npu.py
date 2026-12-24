# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.kda.backends.triton_ascend.wy_bwd_cube import (
    chunk_kda_bwd_wy_dqkg_cube_npu,
    use_wy_cube_npu,
)


def _ref_wy_dqkg_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    chunk_size: int = 64,
):
    """Exact per-chunk FP32 reference for KDA WY backward equations."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    NT = (T + BT - 1) // BT

    if HV != H:
        rep = HV // H
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    dq = torch.zeros((B, T, HV, K), dtype=torch.float32)
    dk = torch.zeros((B, T, HV, K), dtype=torch.float32)
    dv2 = torch.zeros((B, T, HV, V), dtype=v.dtype)
    db = torch.zeros((B, T, HV), dtype=torch.float32)
    dg = torch.zeros((B, T, HV, K), dtype=torch.float32)
    dA = torch.zeros((B, T, HV, BT), dtype=torch.float32)

    for b in range(B):
        for hv in range(HV):
            for c in range(NT):
                t0 = c * BT
                t1 = min((c + 1) * BT, T)
                L = t1 - t0

                q_c = q[b, t0:t1, hv].float()
                k_c = k[b, t0:t1, hv].float()
                v_c = v[b, t0:t1, hv].float()
                vn_c = v_new[b, t0:t1, hv].float()
                g_c = g[b, t0:t1, hv].float()
                beta_c = beta[b, t0:t1, hv].float()
                A_c = A[b, t0:t1, hv, :L].float()
                do_c = do[b, t0:t1, hv].float()
                dv_c = dv[b, t0:t1, hv].float()
                h_c = h[b, c, hv].float()
                dh_c = dh[b, c, hv].float()
                if state_v_first:
                    h_c = h_c.transpose(-1, -2)
                    dh_c = dh_c.transpose(-1, -2)

                dw_c = -(dv_c @ h_c.T)
                dqg_c = do_c @ h_c.T
                dkg_c = vn_c @ dh_c.T

                exp_g = torch.exp2(g_c)
                g_end = g_c[-1]
                exp_g_end = torch.exp2(g_end)

                dq_c = dqg_c * exp_g * scale
                kbg = k_c * beta_c[:, None] * exp_g
                vb = v_c * beta_c[:, None]
                grad_a = dw_c @ kbg.T + dv_c @ vb.T

                dA_c = -(A_c.T @ grad_a @ A_c.T)
                dA_c = torch.tril(dA_c, diagonal=-1)

                dkgb = A_c.T @ dw_c
                dvb = A_c.T @ dv_c

                dk_base = dkg_c * torch.exp2(g_end[None, :] - g_c)
                dkgb_exp_g = dkgb * exp_g
                dkgb_exp_g_beta = dkgb_exp_g * beta_c[:, None]

                dk_c = dk_base + dkgb_exp_g_beta
                dv2_c = (dvb * beta_c[:, None]).to(v.dtype)
                db_c = (dkgb_exp_g * k_c).sum(dim=-1) + (dvb * v_c).sum(dim=-1)

                state_b = (h_c * dh_c).sum(dim=-1) * exp_g_end
                k_dk_base = k_c * dk_base
                boundary = state_b + k_dk_base.sum(dim=0)

                dg_c = q_c * dq_c - k_dk_base + k_c * dkgb_exp_g_beta
                dg_c[-1] += boundary

                dq[b, t0:t1, hv] = dq_c
                dk[b, t0:t1, hv] = dk_c
                dv2[b, t0:t1, hv] = dv2_c
                db[b, t0:t1, hv] = db_c
                dg[b, t0:t1, hv] = dg_c
                dA[b, t0:t1, hv, :L] = dA_c

    return dq, dk, dv2, db, dg, dA


def _make_inputs(B, T, H, HV, K, V, BT, dtype, state_v_first):
    torch.manual_seed(42)
    NT = (T + BT - 1) // BT
    q = torch.randn(B, T, H, K, dtype=dtype) * 0.2
    k = torch.randn(B, T, H, K, dtype=dtype) * 0.2
    v = torch.randn(B, T, HV, V, dtype=dtype) * 0.2
    v_new = torch.randn(B, T, HV, V, dtype=dtype) * 0.2
    g = -torch.rand(B, T, HV, K, dtype=torch.float32) * 0.5
    beta = torch.rand(B, T, HV, dtype=torch.float32) * 0.5
    # Unit lower-triangular A per chunk
    A_raw = torch.randn(B, NT, HV, BT, BT, dtype=torch.float32) * 0.05
    eye = torch.eye(BT, dtype=torch.float32)
    A_chunks = torch.tril(A_raw, diagonal=-1) + eye
    A = A_chunks.permute(0, 1, 3, 2, 4).reshape(B, NT * BT, HV, BT)[:, :T].contiguous().to(dtype)

    state_shape = (B, NT, HV, V, K) if state_v_first else (B, NT, HV, K, V)
    h = torch.randn(state_shape, dtype=dtype) * 0.2
    dh = torch.randn(state_shape, dtype=dtype) * 0.2
    do = torch.randn(B, T, HV, V, dtype=dtype) * 0.2
    dv = torch.randn(B, T, HV, V, dtype=dtype) * 0.2
    return q, k, v, v_new, g, beta, A, h, do, dh, dv


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "K", "V", "state_v_first", "nt_slice"),
    [
        (1, 64, 2, 2, 32, 32, False, 128),
        (2, 130, 2, 2, 32, 32, False, 128),
        (1, 192, 2, 4, 32, 48, True, 2),
    ],
)
def test_wy_bwd_cube_npu_fp32_exact(B, T, H, HV, K, V, state_v_first, nt_slice):
    BT = 64
    scale = K ** -0.5
    q, k, v, v_new, g, beta, A, h, do, dh, dv = _make_inputs(
        B, T, H, HV, K, V, BT, torch.float32, state_v_first,
    )
    ref = _ref_wy_dqkg_bwd(
        q, k, v, v_new, g, beta, A, h, do, dh, dv,
        scale=scale, state_v_first=state_v_first, chunk_size=BT,
    )
    out = chunk_kda_bwd_wy_dqkg_cube_npu(
        q, k, v, v_new, g, beta, A, h, do, dh, dv,
        scale=scale, state_v_first=state_v_first, chunk_size=BT,
        matmul_dtype=torch.float32, nt_slice=nt_slice,
    )
    for r, o in zip(ref, out, strict=True):
        assert o.shape == r.shape
        assert o.dtype == r.dtype
        torch.testing.assert_close(o, r, atol=1e-4, rtol=1e-4)


def test_wy_bwd_cube_npu_bf16_accuracy():
    B, T, H, HV, K, V, BT = 1, 128, 2, 2, 64, 64, 64
    scale = K ** -0.5
    q, k, v, v_new, g, beta, A, h, do, dh, dv = _make_inputs(
        B, T, H, HV, K, V, BT, torch.bfloat16, False,
    )
    ref = _ref_wy_dqkg_bwd(
        q, k, v, v_new, g, beta, A, h, do, dh, dv,
        scale=scale, state_v_first=False, chunk_size=BT,
    )
    out = chunk_kda_bwd_wy_dqkg_cube_npu(
        q, k, v, v_new, g, beta, A, h, do, dh, dv,
        scale=scale, state_v_first=False, chunk_size=BT,
    )
    for r, o in zip(ref, out, strict=True):
        assert o.shape == r.shape
        assert o.dtype == r.dtype
        cos = torch.nn.functional.cosine_similarity(
            o.float().reshape(-1), r.float().reshape(-1), dim=0,
        )
        assert cos.item() > 0.999


def test_wy_cube_env_toggle(monkeypatch):
    monkeypatch.delenv("FLA_NPU_KDA_WY_CUBE", raising=False)
    assert use_wy_cube_npu() is True
    monkeypatch.setenv("FLA_NPU_KDA_WY_CUBE", "0")
    assert use_wy_cube_npu() is False
    monkeypatch.setenv("FLA_NPU_KDA_WY_CUBE", "false")
    assert use_wy_cube_npu() is False
    monkeypatch.setenv("FLA_NPU_KDA_WY_CUBE", "1")
    assert use_wy_cube_npu() is True
