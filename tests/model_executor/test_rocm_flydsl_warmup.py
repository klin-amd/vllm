# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from vllm.model_executor.warmup import rocm_flydsl_warmup as fw


def _worker():
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=2048,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    layers = [
        SimpleNamespace(
            use_aiter_vit_fused_attn=True,
            num_attention_heads_per_partition=16,
            hidden_size_per_attention_head=64,
        ),
        SimpleNamespace(impl=SimpleNamespace(_flydsl_unified_attention=Mock())),
        SimpleNamespace(num_k_heads=16, num_v_heads=16, head_k_dim=128, head_v_dim=128),
        SimpleNamespace(mlp_packed=True, mlp_gelu=None),
        SimpleNamespace(mlp_packed=True, mlp_gelu=True),
        SimpleNamespace(fc2_packed=True, bias=None),
        SimpleNamespace(fc2_packed=True, bias=True),
    ]
    return SimpleNamespace(
        vllm_config=config,
        device=torch.device("cpu"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=12),
        get_model=lambda: SimpleNamespace(modules=lambda: layers * 2),
    )


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201", "gfx942"])
@pytest.mark.parametrize("enabled", [True, False])
def test_warmup_once_per_enabled_path(monkeypatch, arch, enabled):
    worker = _worker()
    layers = worker.get_model().modules()
    monkeypatch.setattr(fw.envs, "VLLM_ROCM_USE_FLYDSL_GDN", enabled)
    monkeypatch.setattr(fw.envs, "VLLM_ROCM_USE_FLYDSL_MLP", enabled)
    monkeypatch.setattr(fw.envs, "VLLM_ROCM_USE_FLYDSL_FC2", enabled)
    if not enabled:
        layers[0].use_aiter_vit_fused_attn = False
        layers[1].impl._flydsl_unified_attention = None
    props = SimpleNamespace(gcnArchName=arch + ":xnack-")
    with (
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(torch.cuda, "device"),
        patch.object(fw, "_target_matches", return_value=True) as check,
        patch.object(fw, "_warm_attention") as attention,
        patch.object(fw, "_warm_vision") as vision,
        patch.object(fw, "_warm_gdn") as gdn,
        patch.object(fw, "_warm_mlp") as mlp,
        patch.object(fw, "_warm_fc2") as fc2,
    ):
        fw.rocm_flydsl_warmup(worker)
    if enabled and arch in ("gfx1151", "gfx1201"):
        check.assert_called_once_with(arch)
        attention.assert_called_once_with(layers[1], 2048, 12)
        vision.assert_called_once_with(arch)
    else:
        check.assert_not_called()
        attention.assert_not_called()
        vision.assert_not_called()
    if enabled and arch == "gfx1201":
        gdn.assert_called_once_with(2048, 12)
        assert mlp.call_args_list == [call(layers[3], False), call(layers[4], True)]
        assert fc2.call_args_list == [
            call(layers[5], False, 2048),
            call(layers[6], True, 2048),
        ]
    else:
        gdn.assert_not_called()
        mlp.assert_not_called()
        fc2.assert_not_called()


def test_skip_other_models_before_device_access():
    worker = _worker()
    worker.vllm_config.model_config.hf_text_config = SimpleNamespace(model_type="other")
    fw.rocm_flydsl_warmup(worker)


@pytest.mark.parametrize(
    ("arch", "budget", "totals"),
    [
        ("gfx1151", 5632, {256, 2048}),
        ("gfx1201", 2048, {256, 2048}),
        ("gfx1201", 3072, {256, 2048, 3072}),
        ("gfx1201", 8192, {256, 2048, 4096, 5632}),
    ],
)
def test_attention_uses_private_cache_and_valid_offsets(arch, budget, totals):
    cache = torch.ones((2, 2, 576, 512), dtype=torch.bfloat16)
    launch = Mock()
    impl = SimpleNamespace(
        _use_shuffle_kv=False,
        _shuffle_kv_layout=False,
        scale=0.0625,
        _flydsl_arch=arch,
        _flydsl_unified_attention=launch,
        _split_kv_cache=lambda x: x.transpose(1, 2).chunk(2, -1),
    )
    fw._warm_attention(SimpleNamespace(impl=impl, kv_cache=cache), budget, 12)
    assert launch.call_count == 4 * (len(totals) + 1)
    assert {c.args[0].shape[0] for c in launch.call_args_list} == (
        totals | {1, 4, 6, 9}
    )
    for invocation in launch.call_args_list:
        q, k, v, _, cu, longest, lengths = invocation.args[:7]
        assert k.stride() == v.stride() == cache.transpose(1, 2).stride()
        assert k.untyped_storage().data_ptr() != cache.data_ptr()
        assert cu[0] == 0 and cu[-1] == q.shape[0]
        assert torch.equal(cu.diff(), lengths)
        assert longest == lengths.max()
        assert invocation.args[11].max() < k.shape[0]
    assert (cache == 1).all()


def test_skip_mismatched_compiler_target():
    worker = _worker()
    props = SimpleNamespace(gcnArchName="gfx1201")
    with (
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(fw, "_target_matches", return_value=False),
        patch.object(torch.cuda, "device") as device,
    ):
        fw.rocm_flydsl_warmup(worker)
    device.assert_not_called()


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201", "gfx942"])
def test_compiler_target_uses_selected_device(monkeypatch, arch):
    worker = _worker()
    monkeypatch.delenv("FLYDSL_GPU_ARCH", raising=False)
    monkeypatch.setattr(fw.envs, "VLLM_ROCM_USE_AITER", True)
    props = SimpleNamespace(gcnArchName=arch + ":xnack-")
    with patch.object(torch.cuda, "get_device_properties", return_value=props) as query:
        fw.set_flydsl_warmup_arch(worker)
        query.assert_called_once_with(worker.device)
        expected = None if arch == "gfx942" else arch
        assert os.getenv("FLYDSL_GPU_ARCH") == expected
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "explicit")
        fw.set_flydsl_warmup_arch(worker)
        assert os.environ["FLYDSL_GPU_ARCH"] == "explicit"
