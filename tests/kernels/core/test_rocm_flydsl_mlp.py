# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm import envs
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers import rocm_flydsl_mlp as mlp
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.warmup.rocm_flydsl_warmup import _warm_fc2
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

    hits: list[bool] = []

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


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("vision", [False, True])
@torch.inference_mode()
def test_flydsl_fc2(monkeypatch, vision):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    pytest.importorskip("aiter.ops.flydsl.mlp_gfx1201")
    ops = pytest.importorskip("aiter.ops.flydsl.fc2_gfx1201")
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_FLYDSL_MLP", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_FLYDSL_FC2", False)
    config = VllmConfig()
    torch.manual_seed(42)
    n, k = (1024, 4096) if vision else (2048, 6144)
    fc1 = torch.nn.Linear(
        n, k if vision else 2 * k, bias=vision, dtype=torch.bfloat16, device="cuda"
    )
    fc2 = torch.nn.Linear(k, n, bias=vision, dtype=torch.bfloat16, device="cuda")
    fc2.quant_method = UnquantizedLinearMethod()

    def enable():
        fc1.quant_method = UnquantizedLinearMethod()
        with set_current_vllm_config(config):
            mlp.enable_flydsl_mlp(fc1, vision=vision, fc2=fc2)
        assert isinstance(fc1.quant_method, mlp._PackedMLPMethod)

    enable()
    assert type(fc2.quant_method) is UnquantizedLinearMethod
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_FLYDSL_FC2", True)
    config.parallel_config.pipeline_parallel_size = 2
    enable()
    assert type(fc2.quant_method) is UnquantizedLinearMethod
    config.parallel_config.pipeline_parallel_size = 1
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "aiter.ops.flydsl.fc2_gfx1201", None)
        enable()
        assert type(fc2.quant_method) is UnquantizedLinearMethod
    enable()
    fc2.quant_method.process_weights_after_loading(fc2)
    packed = fc2.fc2_packed
    assert "fc2_packed" not in fc2.state_dict()

    hits: list[bool] = []
    launch = ops.fc2_residual

    def record(*args):
        out = launch(*args)
        hits.append(out is not None)
        return out

    monkeypatch.setattr(ops, "fc2_residual", record)
    with torch.device("cuda"):
        _warm_fc2(fc2, vision, max_tokens=5632)
    assert hits == [True] * (2 if vision else 4)
    hits.clear()
    for rows in (1, 257, 2112, 12288) if vision else (1, 551, 704, 2048, 4096, 5632):
        shape = (rows, 1) if vision else (rows,)
        x = torch.randn(*shape, k, dtype=torch.bfloat16, device="cuda")
        residual = torch.randn(*shape, n, dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = torch.ops.vllm.rocm_flydsl_fc2_residual(
                x, fc2.weight, packed, fc2.bias, residual
            )
        residual.add_(1)
        graph.replay()
        assert out.shape == residual.shape and out.dtype == torch.bfloat16
        if rows == 1:
            ref = F.linear(x, fc2.weight, fc2.bias) + residual
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
        else:
            bias = fc2.bias.float() if vision else None
            ref = F.linear(x.float(), fc2.weight.float(), bias) + residual.float()
            assert (out.float() - ref).norm() < 0.003 * ref.norm()
    assert hits == [False] + [True] * (3 if vision else 5)
    fc2.weight.zero_()
    fc2.quant_method.process_weights_after_loading(fc2)
    assert packed is fc2.fc2_packed
    assert torch.count_nonzero(packed) == 0
