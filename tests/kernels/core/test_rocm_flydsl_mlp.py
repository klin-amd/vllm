# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm import envs
from vllm.model_executor.layers import rocm_flydsl_mlp as mlp
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform


def test_opt_out(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_FLYDSL_MLP", False)
    layer = torch.nn.Linear(1, 1)
    mlp.enable_flydsl_mlp(layer, vision=True)
    assert not hasattr(layer, "quant_method")


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("vision", [False, True])
@torch.inference_mode()
def test_flydsl_mlp(monkeypatch, vision):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    ops = pytest.importorskip("aiter.ops.flydsl.mlp_gfx1201")
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_FLYDSL_MLP", True)
    config = SimpleNamespace(
        lora_config=None, parallel_config=SimpleNamespace(tensor_parallel_size=2)
    )
    monkeypatch.setattr(mlp, "get_current_vllm_config", lambda: config)
    k, n, m = (1024, 4096, 257) if vision else (2048, 12288, 551)
    layer = torch.nn.Linear(k, n, bias=vision, dtype=torch.bfloat16, device="cuda")
    layer.quant_method = UnquantizedLinearMethod()
    mlp.enable_flydsl_mlp(layer, vision=vision)
    assert type(layer.quant_method) is UnquantizedLinearMethod
    config.parallel_config.tensor_parallel_size = 1
    mlp.enable_flydsl_mlp(layer, vision=vision)
    layer.quant_method.process_weights_after_loading(layer)
    packed = layer.mlp_packed
    assert "mlp_packed" not in layer.state_dict()
    assert "mlp_gelu" not in layer.state_dict()

    hits = []

    def record(*args):
        result = projection(*args)
        hits.append(result is not None)
        return result

    projection = ops.mlp_projection
    monkeypatch.setattr(ops, "mlp_projection", record)

    def forward(x):
        return torch.ops.vllm.rocm_flydsl_mlp(
            x, layer.weight, layer.mlp_packed, layer.bias, layer.mlp_gelu
        )

    x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16)
    for inp in (x, x[:, :1]):
        y = forward(inp)
        ref = F.linear(inp, layer.weight, layer.bias)
        if vision:
            ref = F.gelu(ref)
        else:
            gate, up = ref.float().chunk(2, dim=-1)
            ref = (F.silu(gate) * up).bfloat16()
        assert y.shape == ref.shape
        assert (y.float() - ref.float()).norm() < 0.001 * ref.float().norm()
    assert hits == [True, False]

    layer.weight.zero_()
    layer.quant_method.process_weights_after_loading(layer)
    assert packed is layer.mlp_packed
    assert torch.count_nonzero(packed) == 0
