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


@pytest.mark.parametrize(
    ("rows", "batch", "supported"),
    [
        (1023, 6, False),
        (1024, 3, True),
        (2048, 6, True),
        (2048, 11, True),
        (2673, 9, True),
        (4096, 10, True),
        (4097, 12, True),
        (5632, 12, True),
        (5633, 6, False),
        (2048, 13, False),
    ],
)
@torch.inference_mode()
def test_mixed_conv_prep(monkeypatch, rows, batch, supported):
    """Use real scheduler tiles and verify fallback leaves history untouched."""
    prefix = (1, 1) + tuple((2, 7, 9)[i % 3] for i in range(batch - 3))
    lengths = (*prefix, rows - sum(prefix))
    _, _, _, cu, _ = _inputs(lengths)
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _try_gdn_conv_prep,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    tiles, batch_ptr, offset_ptr = compute_causal_conv1d_metadata(
        cu.cpu(), device=cu.device
    )
    ids = torch.arange(batch, 0, -1, dtype=torch.int32, device=cu.device)
    history = ids % 2 == 0
    meta = GDNAttentionMetadata(
        num_prefills=batch - 2,
        num_prefill_tokens=rows - 2,
        num_decodes=2,
        num_decode_tokens=2,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=rows,
        has_initial_state=history,
        non_spec_query_start_loc=cu,
        non_spec_state_indices_tensor=ids,
        nums_dict=tiles,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=offset_ptr,
    )

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=cu.device)

    x = rand(rows, 8192)[:, :6144]
    weight = rand(6144, 4)
    b, a = rand(rows, 32).chunk(2, dim=-1)
    log, bias = rand(16).float(), rand(16)
    storage = rand(batch + 1, 96, 6144)
    state = storage[:, :3].transpose(1, 2)
    ref = storage.clone()
    args = (weight, state, a, b, log, bias, meta)
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN", "0")
    assert _try_gdn_conv_prep(x, *args) is None
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN", "1")
    assert _try_gdn_conv_prep(x.contiguous(), *args) is None
    assert torch.equal(storage, ref)

    got = _try_gdn_conv_prep(x, *args)
    if not supported:
        assert got is None
        assert torch.equal(storage, ref)
        return
    assert got is not None
    y = causal_conv1d_fn(
        x.T,
        weight,
        None,
        ref[:, :3].transpose(1, 2),
        cu,
        ids,
        history,
        "silu",
        metadata=meta,
    ).T
    expected = fused_post_conv_prep(
        y[2:],
        a[2:],
        b[2:],
        log,
        bias,
        16,
        128,
        128,
        True,
        False,
    )
    assert torch.equal(storage, ref)
    torch.testing.assert_close(got[0], y[:2], rtol=0.008, atol=1e-4)
    for actual, target in zip(got[1:], expected, strict=True):
        if target.dtype == torch.float32:
            torch.testing.assert_close(actual, target, rtol=2e-6, atol=2e-6)
        else:
            torch.testing.assert_close(actual, target, rtol=0.008, atol=1e-4)


@pytest.mark.parametrize("decode_only_storage", [False, True])
@torch.inference_mode()
def test_mixed_gdn_state(monkeypatch, decode_only_storage):
    """Check direct writes against the split, gather and scatter path."""
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule_fwd,
    )
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_offsets
    from vllm.third_party.flash_linear_attention.ops.mixed_gdn_gfx1201 import (
        try_mixed_gdn,
    )
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    lengths = (1, 63, 64, 65)
    k, g, beta, cu, ci = _inputs(lengths)
    q, v = k.clone(), torch.randn_like(k)
    co = prepare_chunk_offsets(cu, 64)
    d, n = 2, 2 + sum(lengths)
    starts = torch.cat([cu.new_tensor([0, 1]), cu + d])
    ids = cu.new_tensor([6, 3, 2, 5, 1, 4])
    valid = torch.tensor([False, True, False, True], device=cu.device)
    meta = GDNAttentionMetadata(
        num_decodes=d,
        num_decode_tokens=d,
        num_prefills=len(lengths),
        num_prefill_tokens=n - d,
        num_actual_tokens=n,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        non_spec_query_start_loc=starts,
        non_spec_state_indices_tensor=ids,
        prefill_state_indices=ids[d:],
        prefill_has_initial_state=valid,
        prefill_query_start_loc=cu,
        chunk_indices=ci,
        chunk_offsets=co,
    )

    def rand(*shape):
        return torch.randn(*shape, device=k.device, dtype=k.dtype)

    packed = rand(d if decode_only_storage else n, 8192)[:, :6144]
    b, a = rand(n, 32).chunk(2, dim=-1)
    log, bias = rand(16).float(), rand(16)
    storage = torch.randn(8, 17, 128, 128, device=k.device, dtype=torch.float32)
    ref = storage.clone()
    pool, expected = storage[:, :16], ref[:, :16]
    out = k.new_full((n + 1, 16, 128), -7)
    args = (packed, a, b, log, bias, pool, out, meta, q, k, v, g, beta)
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN_WY", "0")
    assert not try_mixed_gdn(*args)
    assert torch.equal(storage, ref)
    assert (out == -7).all()
    monkeypatch.setenv("VLLM_ROCM_USE_FLYDSL_GDN_WY", "1")

    dq, dk, dv = (
        t.contiguous().view(1, d, 16, 128) for t in packed[:d].chunk(3, dim=-1)
    )
    decode, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=log,
        a=a[:d].contiguous(),
        b=b[:d].contiguous(),
        dt_bias=bias,
        q=dq,
        k=dk,
        v=dv,
        initial_state=expected,
        inplace_final_state=True,
        cu_seqlens=starts[: d + 1],
        ssm_state_indices=ids,
        use_qk_l2norm_in_kernel=True,
    )
    pages = ids[d:].long()
    initial = expected[pages]
    initial[~valid] = 0
    _, prefill, _, final, *_ = chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, 128**-0.5, initial, True, cu, ci, co, discard_inverse=True
    )
    expected.index_copy_(0, pages, final)
    assert try_mixed_gdn(*args)
    assert torch.equal(out[:d], decode[0])
    assert torch.equal(out[d:n], prefill[0])
    assert (out[n] == -7).all()
    assert torch.equal(storage, ref)
