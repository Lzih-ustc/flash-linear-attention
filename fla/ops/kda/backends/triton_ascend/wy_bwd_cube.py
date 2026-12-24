# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Cube-friendly batched GEMM WY backward for KDA on Ascend NPU.

Expresses the dense KDA WY backward (`dq, dk, dv, db, dg, dA`) as chunk-sliced,
grouped `torch.bmm` GEMMs that map directly onto Ascend Cube units, followed by
an FP32 epilogue, while bounding peak intermediate memory via `nt_slice`.
"""

from __future__ import annotations

import os

import torch

_TRIL_MASK_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def use_wy_cube_npu() -> bool:
    """Return True when the opt-in Ascend Cube WY backward path is enabled.

    Set ``FLA_NPU_KDA_WY_CUBE=1`` to enable. Defaults to disabled (``0``) so
    existing Triton-Ascend WY backward behavior remains unchanged unless opted in.
    """
    return os.environ.get("FLA_NPU_KDA_WY_CUBE", "0").strip().lower() in ("1", "true", "yes")


def _default_nt_slice() -> int:
    raw = os.environ.get("FLA_NPU_KDA_WY_CUBE_NT_SLICE")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 128


def _get_strict_lower_mask(bt: int, device: torch.device) -> torch.Tensor:
    key = (bt, device)
    mask = _TRIL_MASK_CACHE.get(key)
    if mask is None:
        mask = torch.tril(torch.ones((bt, bt), dtype=torch.bool, device=device), diagonal=-1)
        _TRIL_MASK_CACHE[key] = mask
    return mask


@torch.no_grad()
def chunk_kda_bwd_wy_dqkg_cube_npu(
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
    scale: float | None = None,
    state_v_first: bool = False,
    chunk_size: int = 64,
    matmul_dtype: torch.dtype | None = None,
    nt_slice: int | None = None,
):
    """Cube-friendly chunk-sliced batched GEMM KDA WY backward for dense inputs.

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        v: [B, T, HV, V]
        v_new: [B, T, HV, V]
        g: [B, T, HV, K] (base-2 chunk-cumulative log-decay)
        beta: [B, T, HV]
        A: [B, T, HV, BT] (lower-triangular inverse WY matrix)
        h: [B, NT, HV, K, V] (or [B, NT, HV, V, K] when state_v_first=True)
        do: [B, T, HV, V]
        dh: [B, NT, HV, K, V] (or [B, NT, HV, V, K] when state_v_first=True)
        dv: [B, T, HV, V]
        scale: Attention scale factor (defaults to K ** -0.5)
        state_v_first: Whether h/dh store V before K
        chunk_size: Chunk size BT (typically 64)
        matmul_dtype: GEMM dtype (defaults to q.dtype for fp16/bf16, else fp32)
        nt_slice: Number of chunks processed per slice to bound peak memory

    Returns:
        (dq, dk, dv2, db, dg, dA) matching chunk_kda_bwd_wy_dqkg_npu.
    """
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if scale is None:
        scale = K ** -0.5
    if matmul_dtype is None:
        matmul_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.float32
    if nt_slice is None:
        nt_slice = _default_nt_slice()

    device = q.device
    NT = (T + BT - 1) // BT
    gva_rep = HV // H if HV != H else 1

    dq = torch.empty((B, T, HV, K), device=device, dtype=torch.float32)
    dk = torch.empty((B, T, HV, K), device=device, dtype=torch.float32)
    dv2 = torch.empty((B, T, HV, V), device=device, dtype=v.dtype)
    db = torch.empty((B, T, HV), device=device, dtype=torch.float32)
    dg = torch.empty((B, T, HV, K), device=device, dtype=torch.float32)
    dA = torch.empty((B, T, HV, BT), device=device, dtype=torch.float32)

    strict_lower = _get_strict_lower_mask(BT, device).unsqueeze(0)  # (1, BT, BT)

    for c0 in range(0, NT, nt_slice):
        c1 = min(c0 + nt_slice, NT)
        S = c1 - c0
        t0 = c0 * BT
        t1 = min(c1 * BT, T)
        t_len = t1 - t0
        need_pad = t_len < S * BT
        M = B * S * HV

        def _slice_to_m(x: torch.Tensor, last_dim: int | None, repeat_h: int = 1) -> torch.Tensor:
            xs = x[:, t0:t1]
            if repeat_h > 1:
                # Expand GVA heads inside the chunk slice so extra memory stays O(nt_slice).
                xs = xs.repeat_interleave(repeat_h, dim=2)
            if need_pad:
                p = S * BT - t_len
                if last_dim is None:
                    xs = torch.cat([xs, torch.zeros((B, p, HV), device=device, dtype=xs.dtype)], dim=1)
                else:
                    xs = torch.cat([xs, torch.zeros((B, p, HV, last_dim), device=device, dtype=xs.dtype)], dim=1)
            if last_dim is None:
                return xs.reshape(B, S, BT, HV).permute(0, 1, 3, 2).reshape(M, BT)
            return xs.reshape(B, S, BT, HV, last_dim).permute(0, 1, 3, 2, 4).reshape(M, BT, last_dim)

        h_raw = h[:, c0:c1]
        dh_raw = dh[:, c0:c1]
        if state_v_first:
            h_raw = h_raw.transpose(-1, -2)
            dh_raw = dh_raw.transpose(-1, -2)
        h_f = h_raw.reshape(M, K, V)
        dh_f = dh_raw.reshape(M, K, V)
        h_mm = h_f.to(matmul_dtype) if h_f.dtype != matmul_dtype else h_f
        dh_mm = dh_f.to(matmul_dtype) if dh_f.dtype != matmul_dtype else dh_f

        q_m = _slice_to_m(q, K, repeat_h=gva_rep)
        k_m = _slice_to_m(k, K, repeat_h=gva_rep)
        v_m = _slice_to_m(v, V)
        vn_m = _slice_to_m(v_new, V)
        do_m = _slice_to_m(do, V)
        dv_m = _slice_to_m(dv, V)
        g_m = _slice_to_m(g, K).float()
        beta_m = _slice_to_m(beta, None).float()  # (M, BT)
        A_m = _slice_to_m(A, BT)

        dv_mm = dv_m.to(matmul_dtype) if dv_m.dtype != matmul_dtype else dv_m
        do_mm = do_m.to(matmul_dtype) if do_m.dtype != matmul_dtype else do_m
        vn_mm = vn_m.to(matmul_dtype) if vn_m.dtype != matmul_dtype else vn_m
        A_T_mm = (A_m.to(matmul_dtype) if A_m.dtype != matmul_dtype else A_m).transpose(-1, -2).contiguous()

        # GEMM 1 (fused): [dv; do] @ h^T -> [-dw; dqg] (reads h once)
        dv_do_mm = torch.cat((dv_mm, do_mm), dim=1)  # (M, 2*BT, V)
        dw_dqg = torch.bmm(dv_do_mm, h_mm.transpose(-1, -2))  # (M, 2*BT, K)
        dw_mm = -dw_dqg[:, :BT, :]
        dqg_f = dw_dqg[:, BT:, :].float()
        del dv_do_mm, dw_dqg

        # GEMM 2: dkg = v_new @ dh^T -> (M, BT, K)
        dkg_f = torch.bmm(vn_mm, dh_mm.transpose(-1, -2)).float()

        # Vector prep: exp_g, kbg, vb, dq
        exp_g = torch.exp2(g_m)
        beta_col = beta_m.unsqueeze(-1)  # (M, BT, 1)
        k_f = k_m.float()
        v_f = v_m.float()
        kbg_mm = (k_f * beta_col * exp_g).to(matmul_dtype)
        vb_mm = (v_f * beta_col).to(matmul_dtype)
        dq_m = dqg_f * exp_g * scale
        del dqg_f

        # GEMM 3 (fused): grad_a = dw @ kbg^T + dv @ vb^T via [dw, dv] @ [kbg, vb]^T
        dw_dv_mm = torch.cat((dw_mm, dv_mm), dim=2)  # (M, BT, K+V)
        kbg_vb_mm = torch.cat((kbg_mm, vb_mm), dim=2)  # (M, BT, K+V)
        grad_a_mm = torch.bmm(dw_dv_mm, kbg_vb_mm.transpose(-1, -2))  # (M, BT, BT)
        del kbg_mm, vb_mm, kbg_vb_mm

        # GEMM 4 & 5: dA = tril(- A^T @ grad_a @ A^T, -1)
        temp_a = torch.bmm(A_T_mm, grad_a_mm)  # (M, BT, BT)
        dA_m = -torch.bmm(temp_a, A_T_mm).float()
        dA_m.masked_fill_(~strict_lower, 0.0)
        del grad_a_mm, temp_a

        # GEMM 6 (fused): [dkgb, dvb] = A^T @ [dw, dv] -> (M, BT, K+V)
        dkgb_dvb = torch.bmm(A_T_mm, dw_dv_mm)
        dkgb_f = dkgb_dvb[:, :, :K].float()
        dvb_f = dkgb_dvb[:, :, K:].float()
        del dw_dv_mm, dkgb_dvb, A_T_mm, dw_mm

        # FP32 epilogue: dk_base, dk, dv2, db, boundary, dg
        if not need_pad:
            g_end = g_m[:, -1, :]  # (M, K)
        else:
            last_idx = torch.full((S,), BT - 1, device=device, dtype=torch.long)
            last_idx[-1] = (t_len - 1) % BT
            g_5d = g_m.view(B, S, HV, BT, K)
            idx_5d = last_idx.view(1, S, 1, 1, 1).expand(B, S, HV, 1, K)
            g_end = g_5d.gather(3, idx_5d).reshape(M, K)

        exp_g_end = torch.exp2(g_end)
        dk_base = dkg_f * torch.exp2(g_end.unsqueeze(1) - g_m)
        del dkg_f

        dkgb_exp_g = dkgb_f * exp_g
        dkgb_exp_g_beta = dkgb_exp_g * beta_col
        dk_m = dk_base + dkgb_exp_g_beta
        dv2_m = (dvb_f * beta_col).to(v.dtype)
        db_m = (dkgb_exp_g * k_f).sum(dim=-1) + (dvb_f * v_f).sum(dim=-1)
        del dkgb_f, dkgb_exp_g, dvb_f

        # State boundary + key boundary added to last row of each chunk
        state_b = (h_f.float() * dh_f.float()).sum(dim=-1) * exp_g_end  # (M, K)
        k_dk_base = k_f * dk_base
        boundary = state_b + k_dk_base.sum(dim=1)  # (M, K)

        dg_m = q_m.float() * dq_m - k_dk_base + k_f * dkgb_exp_g_beta
        if not need_pad:
            dg_m[:, -1, :] += boundary
        else:
            dg_5d = dg_m.view(B, S, HV, BT, K)
            b_5d = boundary.view(B, S, HV, K)
            if S > 1:
                dg_5d[:, :-1, :, -1, :] += b_5d[:, :-1, :, :]
            dg_5d[:, -1, :, (t_len - 1) % BT, :] += b_5d[:, -1, :, :]
        del k_dk_base, dkgb_exp_g_beta, state_b, boundary

        def _store_m(dst: torch.Tensor, src_m: torch.Tensor, last_dim: int | None):
            if last_dim is None:
                out = src_m.view(B, S, HV, BT).permute(0, 1, 3, 2).reshape(B, S * BT, HV)
                dst[:, t0:t1].copy_(out[:, :t_len])
            else:
                out = src_m.view(B, S, HV, BT, last_dim).permute(0, 1, 3, 2, 4).reshape(B, S * BT, HV, last_dim)
                dst[:, t0:t1].copy_(out[:, :t_len])

        _store_m(dq, dq_m, K)
        _store_m(dk, dk_m, K)
        _store_m(dv2, dv2_m, V)
        _store_m(db, db_m, None)
        _store_m(dg, dg_m, K)
        _store_m(dA, dA_m, BT)

    return dq, dk, dv2, db, dg, dA
