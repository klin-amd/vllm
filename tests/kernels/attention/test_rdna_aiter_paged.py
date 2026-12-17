# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@torch.inference_mode()
def test_rdna_paged_attention_opt_in(monkeypatch):
    from vllm.platforms.rocm import on_gfx11, on_gfx1201
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionImpl,
    )
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadata

    if not (on_gfx11() or on_gfx1201()):
        pytest.skip("requires RDNA3 or gfx1201")
    pa = pytest.importorskip("aiter.ops.flydsl.paged_attention_gfx11")
    flag = "VLLM_ROCM_AITER_FLYDSL_UNIFIED_ATTN"

    def backend():
        return RocmAiterUnifiedAttentionImpl(8, 256, 0.0625, 2, None, None, "auto")

    monkeypatch.delenv(flag, raising=False)
    assert (backend()._flydsl_unified_attention is not None) == on_gfx11()
    monkeypatch.setenv(flag, "0")
    assert backend()._flydsl_unified_attention is None
    monkeypatch.setenv(flag, "1")
    impl = backend()
    if on_gfx1201() and not hasattr(pa, "gfx1201_paged_unsupported_reason"):
        assert impl._flydsl_unified_attention is None
        return
    assert impl._flydsl_unified_attention is pa.flydsl_unified_attention

    class Scales:
        _k_scale = _v_scale = torch.ones(1, device="cuda")

    cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    meta = RocmAttentionMetadata(1, 1, cu, 1, cu[1:], cu[:1, None], cu[:1].long())
    q = torch.zeros((1, 8, 256), device="cuda", dtype=torch.bfloat16)
    cache = q.new_zeros((1, 2, 576, 512))
    cache[0, 0, 0, 256:] = 1
    cache[0, 1, 0, 256:] = -1
    out = torch.empty_like(q)
    impl.forward(Scales(), q, None, None, cache, meta, out)
    expected = cache[0, :, 0, 256:].repeat_interleave(4, dim=0)
    assert torch.equal(out[0], expected)
