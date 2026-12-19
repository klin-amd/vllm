# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.platforms import current_platform
from vllm.v1.attention.ops import vit_attn_wrappers


def _noncontiguous_bshd(device: torch.device | None = None) -> torch.Tensor:
    return (
        torch.arange(120, dtype=torch.float32, device=device)
        .reshape(1, 3, 5, 8)
        .transpose(1, 2)
    )


def test_registered_attention_wrapper_fake_layouts():
    with FakeTensorMode():
        q = _noncontiguous_bshd()
        cu_seqlens = torch.tensor([0, 5], dtype=torch.int32)
        max_seqlen = torch.tensor(5, dtype=torch.int32)
        flashinfer_cu_seqlens = torch.tensor([0, 5, 0, 5], dtype=torch.int32)
        sequence_lengths = torch.tensor([5], dtype=torch.int32)

        outputs = (
            torch.ops.vllm.flash_attn_maxseqlen_wrapper(
                q, q, q, 1, False, None, None, cu_seqlens, max_seqlen
            ),
            torch.ops.vllm.triton_attn_wrapper(
                q, q, q, 1, None, cu_seqlens, max_seqlen
            ),
            torch.ops.vllm.torch_sdpa_wrapper(q, q, q, None, None, False),
            torch.ops.vllm.flashinfer_wrapper(
                q,
                q,
                q,
                1.0,
                torch.empty(1, dtype=torch.uint8),
                flashinfer_cu_seqlens,
                max_seqlen,
                sequence_lengths,
                None,
                None,
                None,
                None,
            ),
        )

        assert all(output.is_contiguous() for output in outputs)


def test_aiter_flash_attn_omits_out_and_returns_contiguous_output(
    monkeypatch: pytest.MonkeyPatch,
):
    aiter = ModuleType("aiter")

    def flash_attn_varlen_func(q, k, v, **kwargs):
        assert "out" not in kwargs
        return q

    aiter.__dict__["flash_attn_varlen_func"] = flash_attn_varlen_func
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setattr(
        vit_attn_wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    q = _noncontiguous_bshd()
    assert not q.is_contiguous()

    output = vit_attn_wrappers.flash_attn_maxseqlen_wrapper(q, q, q, 1, True, None)

    assert torch.equal(output, q)
    assert output.is_contiguous()


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires GPU")
def test_sdpa_output_layout_without_cu_seqlens():
    q = _noncontiguous_bshd(torch.device("cuda"))

    output = vit_attn_wrappers.vit_torch_sdpa_wrapper(q, q, q)

    assert output.is_contiguous()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@torch.inference_mode()
@pytest.mark.parametrize("first,second", [(384, 576), (64, 256), (256, 1152)])
def test_gfx1201_vit_mixed_lengths(first, second):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("requires gfx1201")
    pytest.importorskip("aiter.ops.flydsl")
    # Each frame has a distinct constant value. Attention must never mix them.
    total = first + second
    qkv = torch.zeros((total, 1, 3072), device="cuda", dtype=torch.bfloat16)
    qkv[:first, :, 2048:] = 1
    qkv[first:, :, 2048:] = -1
    cos = qkv.new_ones((total, 32))
    cu = torch.tensor([0, first, total], dtype=torch.int32, device="cuda")
    args = (
        qkv,
        16,
        cos,
        torch.zeros_like(cos),
        cu,
        torch.tensor(second, device="cpu"),
        0.125,
    )
    run = rocm_aiter_ops.try_gfx1201_vit_qkv_rope_attn
    assert run(*args) is None
    result = run(*args, allow_mixed_fusion=True)
    from importlib.util import find_spec

    if find_spec("aiter.ops.flydsl.fmha_gfx1201") is None:
        assert result is None
        return
    assert result is not None
    assert torch.equal(result.reshape(total, 1024), qkv[:, 0, 2048:])
    assert (
        run(
            *args[:5],
            torch.tensor(total + 1, device="cpu"),
            0.125,
            allow_mixed_fusion=True,
        )
        is None
    )


@pytest.mark.parametrize(
    "length,expected",
    [
        (0, False),
        (1, True),
        (256, True),
        (1025, True),
        (2048, True),
        (8160, True),
        (8161, False),
    ],
)
def test_gfx1201_vit_length_supported(length, expected):
    from vllm._aiter_ops import rocm_aiter_ops

    assert rocm_aiter_ops.gfx1201_vit_length_supported(length) is expected
