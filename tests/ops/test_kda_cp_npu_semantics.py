# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
import pytest
import torch
import torch.nn.functional as F

from fla.ops.cp.context import get_cp_cu_seqlens
from fla.ops.kda import kcp_npu_compat
from fla.ops.kda.naive import naive_recurrent_kda



def _state_after_prefix(q, k, v, g, beta, h0, end: int) -> torch.Tensor:
    if end == 0:
        return h0.clone()
    _, state = naive_recurrent_kda(
        q=q[:, :end],
        k=k[:, :end],
        v=v[:, :end],
        g=g[:, :end],
        beta=beta[:, :end],
        scale=1.0,
        initial_state=h0,
        output_final_state=True,
    )
    return state

def test_kcp_npu_compat_exports():
    assert hasattr(kcp_npu_compat, "kda_cp_fwd_state_npu")
    assert hasattr(kcp_npu_compat, "kda_cp_bwd_dht_npu")
    assert hasattr(kcp_npu_compat, "_local_affine")
    assert hasattr(kcp_npu_compat, "kda_cp_bwd_dht_npu")


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_kda_cp_contiguous_affine_semantics(world_size: int):
    torch.manual_seed(271828)
    B, T, H, K, V = 1, 128, 2, 16, 16
    q = F.normalize(torch.randn(B, T, H, K), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K), dim=-1)
    v = torch.randn(B, T, H, V) * 0.1
    g = -torch.rand(B, T, H, K) * 0.2
    beta = torch.rand(B, T, H) * 0.8
    h0 = torch.randn(B, H, K, V) * 0.1
    global_cu = torch.tensor([0, T], dtype=torch.int32)

    L = T // world_size
    summaries = []
    for rank in range(world_size):
        ctx = get_cp_cu_seqlens(
            cu_seqlens=global_cu,
            cu_seqlens_cpu=global_cu.long(),
            world_size=world_size,
            rank=rank,
            layout="contiguous",
        )
        assert ctx.cu_seqlens.tolist() == [0, L]
        assert ctx.pre_num_ranks == rank
        assert ctx.post_num_ranks == world_size - rank - 1
        lo, hi = rank * L, (rank + 1) * L
        summaries.append(
            kcp_npu_compat._local_affine(
                q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], g[:, lo:hi], beta[:, lo:hi],
            )
        )
    incoming = h0[0].clone()
    for rank, (M, B_affine) in enumerate(summaries):
        expected = _state_after_prefix(q, k, v, g, beta, h0, rank * L)[0]
        torch.testing.assert_close(incoming, expected, atol=2e-5, rtol=2e-5)
        incoming = torch.einsum("hij,hjv->hiv", M, incoming) + B_affine

    full_state = _state_after_prefix(q, k, v, g, beta, h0, T)[0]
    torch.testing.assert_close(incoming, full_state, atol=2e-5, rtol=2e-5)
