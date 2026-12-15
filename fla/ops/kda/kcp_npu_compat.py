# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend NPU compatibility bridge for KDA Context Parallel (CP) state summaries.

This module is not an alternative KDA implementation. It builds only the
cross-rank affine summaries that generic upstream CP Triton kernels cannot
compile on the current Triton-Ascend/CANN stack. Local outputs and local
gradients remain the upstream chunk_kda implementation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import torch.distributed as dist
import triton

import fla.ops.cp.chunk_delta_h as cp_kernels

def _effective_log_gate(g, *, use_gate_in_kernel, A_log, dt_bias, lower_bound):
    g = g.float()
    if not use_gate_in_kernel:
        return g
    if lower_bound is None:
        if A_log is None:
            raise ValueError("A_log is required when fused KDA gate has no lower bound")
        a = torch.exp(A_log.float()).view(1, 1, -1, 1)
        x = g
        if dt_bias is not None:
            x = x + dt_bias.float().view(1, 1, g.shape[2], g.shape[3])
        return -a * F.softplus(x)
    a = torch.exp(A_log.float()).view(1, 1, -1, 1) if A_log is not None else 1.0
    return float(lower_bound) * torch.sigmoid(a * g)


def _local_affine(q, k, v, g, beta, *, use_gate_in_kernel=False, A_log=None,
                  dt_bias=None, lower_bound=None):
    """Return the exact FP32 KDA state map for this rank: S_out=M S_in+B."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if B != 1 or HV % H:
        raise NotImplementedError("The current KCP Ascend bridge requires B=1 and HV divisible by H")
    if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
        raise NotImplementedError("The current KCP Ascend bridge is FP32-only")
    gate = _effective_log_gate(
        g, use_gate_in_kernel=use_gate_in_kernel, A_log=A_log,
        dt_bias=dt_bias, lower_bound=lower_bound,
    )[0]
    k = k.repeat_interleave(HV // H, dim=2)[0].float()
    v = v[0].float()
    beta = beta[0].float()
    eye = torch.eye(K, device=q.device, dtype=torch.float32).expand(HV, K, K)
    M = eye.clone()
    B_affine = torch.zeros((HV, K, V), device=q.device, dtype=torch.float32)
    for t in range(T):
        kt = k[t]
        decay = torch.exp(gate[t])
        A = (eye - beta[t, :, None, None] * kt[:, :, None] * kt[:, None, :]) * decay[:, None, :]
        b = beta[t, :, None, None] * kt[:, :, None] * v[t, :, None, :]
        B_affine = torch.bmm(A, B_affine) + b
        M = torch.bmm(A, M)
    return M, B_affine


def _merge(grid, h, ag_hm, *, num_ranks, rank, HV, K, V, forward,
           state_v_first):
    cp_kernels.merge_fwd_bwd_kernel[grid](
        h=h,
        ag_hm=ag_hm,
        pre_or_post_num_ranks=num_ranks,
        rank=rank,
        seq_offsets=None,
        init_offsets=None,
        h0_seq_ids=None,
        h0=None,
        h_seq_idx=None,
        HV=HV,
        K=K,
        V=V,
        BK=triton.next_power_of_2(K),
        FORWARD=forward,
        INTRACARD_MODE=False,
        NUM_SEQ_ENTRIES=0,
        STATE_V_FIRST=state_v_first,
        NUM_RANKS_ON_DEVICE=False,
    )


def kda_cp_fwd_state_npu(q, k, v, g, beta, *, context, use_gate_in_kernel=False,
                         A_log=None, dt_bias=None, lower_bound=None,
                         state_v_first=False, use_graph=False):
    """FP32 NPU summary bridge; upstream all-gather and affine prefix merge."""
    if use_graph or context.layout != "contiguous" or len(context.cu_seqlens_cpu) != 2:
        raise NotImplementedError("KCP Ascend bridge supports contiguous, one-sequence, non-graph contexts")
    _, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    rank = dist.get_rank(context.group)
    if context.is_last_rank:
        hm = torch.zeros((HV, K, V + K), device=q.device, dtype=torch.float32)
    else:
        M, B_affine = _local_affine(
            q, k, v, g, beta, use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
        )
        hm = torch.cat((B_affine, M), dim=-1).contiguous()
    ag_hm, _ = cp_kernels.all_gather_into_tensor(hm, group=context.group, async_op=False)
    state_shape = (1, HV, V, K) if state_v_first else (1, HV, K, V)
    initial_state = torch.zeros(state_shape, device=q.device, dtype=torch.float32)
    if not context.is_first_rank:
        grid = lambda meta: (triton.cdiv(V, meta["BV"]), HV)
        _merge(
            grid, initial_state[0], ag_hm,
            num_ranks=context.pre_num_ranks, rank=rank,
            HV=HV, K=K, V=V, forward=True,
            state_v_first=state_v_first,
        )
    return initial_state


def kda_cp_bwd_dht_npu(q, k, v, g, beta, do, *, scale, context,
                       use_gate_in_kernel=False, A_log=None, dt_bias=None,
                       lower_bound=None, state_v_first=False, use_graph=False,
                       dht=None):
    """FP32 NPU reverse summary bridge; gradients stay local to each rank."""
    if dht is not None:
        raise AssertionError("KDA CP does not accept an output-final-state gradient")
    if use_graph or context.layout != "contiguous" or len(context.cu_seqlens_cpu) != 2:
        raise NotImplementedError("KCP Ascend bridge supports contiguous, one-sequence, non-graph contexts")
    _, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    rank = dist.get_rank(context.group)
    M, _ = _local_affine(
        q, k, v, g, beta, use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
    )
    qv = q.repeat_interleave(HV // H, dim=2)[0].float()
    kv = k.repeat_interleave(HV // H, dim=2)[0].float()
    gate = _effective_log_gate(
        g, use_gate_in_kernel=use_gate_in_kernel, A_log=A_log,
        dt_bias=dt_bias, lower_bound=lower_bound,
    )[0]
    betav = beta[0].float()
    do = do[0].float()
    dh = torch.zeros((HV, K, V), device=q.device, dtype=torch.float32)
    eye = torch.eye(K, device=q.device, dtype=torch.float32).expand(HV, K, K)
    for t in range(T - 1, -1, -1):
        dh = dh + float(scale) * qv[t, :, :, None] * do[t, :, None, :]
        decay = torch.exp(gate[t])
        A = (eye - betav[t, :, None, None] * kv[t, :, :, None] * kv[t, :, None, :]) * decay[:, None, :]
        dh = torch.bmm(A.transpose(1, 2), dh)
    backward_M = M.transpose(1, 2).contiguous()
    if context.is_first_rank:
        dhm = torch.zeros((HV, K, V + K), device=q.device, dtype=torch.float32)
    else:
        dhm = torch.cat((dh, backward_M), dim=-1).contiguous()
    ag_dhm, _ = cp_kernels.all_gather_into_tensor(dhm, group=context.group, async_op=False)
    dht_shape = (1, HV, V, K) if state_v_first else (1, HV, K, V)
    dht_local = torch.zeros(dht_shape, device=q.device, dtype=torch.float32)
    if not context.is_last_rank:
        grid = lambda meta: (triton.cdiv(V, meta["BV"]), HV)
        _merge(
            grid, dht_local[0], ag_dhm,
            num_ranks=context.post_num_ranks, rank=rank,
            HV=HV, K=K, V=V, forward=False,
            state_v_first=state_v_first,
        )
    return dht_local, None
