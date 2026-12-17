# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices


def _inputs(lengths):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    torch.manual_seed(123)
    shape = (1, sum(lengths), 16)
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    ci = prepare_chunk_indices(cu, 64)
    k = torch.nn.functional.normalize(
        torch.randn(*shape, 128, device="cuda"), dim=-1
    ).bfloat16()
    g = -torch.rand(shape, device="cuda")
    beta = torch.rand(shape, device="cuda")
    return k, g, beta, cu, ci


@pytest.mark.parametrize("lengths", [(1,), (63, 64, 65), (1, 2043), (8192,)])
@torch.inference_mode()
def test_prefix_kkt(lengths):
    k, g, beta, cu, ci = _inputs(lengths)
    from vllm.third_party.flash_linear_attention.ops.chunk import _try_gdn_prefix
    from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
        chunk_scaled_dot_kkt_fwd,
    )
    from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum

    assert _try_gdn_prefix(k, g, beta, cu, None) is None
    assert _try_gdn_prefix(k.half(), g, beta, cu, ci) is None
    assert _try_gdn_prefix(k, g, beta, cu, ci.long()) is None
    prefix, a = _try_gdn_prefix(k, g, beta, cu, ci)
    ref = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu, chunk_indices=ci)
    expected = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=ref,
        cu_seqlens=cu,
        chunk_indices=ci,
        output_dtype=torch.float32,
    )
    torch.testing.assert_close(prefix, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(a, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("lengths", [(64,), (1, 63, 65), (2041, 7), (8192,)])
@torch.inference_mode()
def test_solve_wy(lengths):
    k, g, beta, cu, ci = _inputs(lengths)
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        _try_gdn_prefix,
        _try_gdn_wy,
    )
    from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
    from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd

    v = torch.randn_like(k)
    prefix, a = _try_gdn_prefix(k, g, beta, cu, ci)
    assert _try_gdn_wy(a, k, v.half(), prefix, beta, cu, ci) is None
    assert _try_gdn_wy(a, k, v, prefix, beta, cu.long(), ci) is None
    w, u = _try_gdn_wy(a, k, v, prefix, beta, cu, ci)
    inv = solve_tril(A=a, cu_seqlens=cu, chunk_indices=ci, output_dtype=k.dtype)
    expected = recompute_w_u_fwd(k, v, beta, prefix, inv, cu, ci)
    for got, ref in zip((w, u), expected):
        assert (got.float() - ref).norm() / ref.float().norm() < 0.003


@pytest.mark.parametrize("tokens", [63, 64])
@torch.inference_mode()
def test_wy_preserves_inverse_when_needed(monkeypatch, tokens):
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule_fwd,
    )

    k, g, beta, cu, ci = _inputs((tokens,))
    v = torch.randn_like(k)
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN_WY", "1")
    args = (k, k, v, g, beta, 128**-0.5, None, False, cu, ci)
    _, ref, inverse, *_ = chunk_gated_delta_rule_fwd(*args)
    assert inverse is not None
    _, out, a, *_ = chunk_gated_delta_rule_fwd(*args, discard_inverse=True)
    assert (a is None) == (tokens >= 64)
    if a is not None:
        assert torch.equal(inverse, a)
        assert torch.equal(ref, out)
    else:
        assert (out.float() - ref).norm() / ref.float().norm() < 0.003
