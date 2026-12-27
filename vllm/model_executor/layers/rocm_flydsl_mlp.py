# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional gfx1201 Qwen MLP projections with per-layer packed weights."""

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


@triton.jit
def _silu_mul_fp32(src, dst, width: tl.constexpr, block: tl.constexpr):
    # Each tile lies within one row. The dispatcher accepts only width 6144.
    i = tl.program_id(0) * block + tl.arange(0, block)
    j = i + (i // width) * width
    gate = tl.load(src + j).to(tl.float32)
    up = tl.load(src + j + width).to(tl.float32)
    tl.store(dst + i, (gate / (1.0 + tl.exp(-gate))) * up)


def _mlp(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    bias: torch.Tensor | None,
    table: torch.Tensor | None,
) -> torch.Tensor:
    from aiter.ops.flydsl.mlp_gfx1201 import mlp_projection

    # Keep the dynamic row decision inside the op for compiled decode graphs.
    y = mlp_projection(x.reshape(-1, x.shape[-1]), packed, bias, table)
    if y is not None:
        return y.view(*x.shape[:-1], y.shape[-1])

    projection = F.linear(x, weight, bias)
    if bias is not None:
        return F.gelu(projection, approximate="none")
    out = x.new_empty((*x.shape[:-1], weight.shape[0] // 2))
    # Keep the projection separate for decode. Match prefill's FP32
    # activation and round only after multiplying by Up.
    if out.shape[-1] != 6144 or weight.shape[0] != 12288:
        raise ValueError("expected stacked Gate/Up with 12288 output features")
    if out.numel():
        _silu_mul_fp32[(out.numel() // 512,)](
            projection, out, width=6144, block=512, num_warps=8
        )
    return out


def _mlp_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    bias: torch.Tensor | None,
    table: torch.Tensor | None,
) -> torch.Tensor:
    size = weight.shape[0] if bias is not None else weight.shape[0] // 2
    return x.new_empty((*x.shape[:-1], size))


class _PackedMLPMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.flydsl.mlp_gfx1201 import gelu_table, pack_mlp_weight

        super().process_weights_after_loading(layer)
        weight = layer.weight.detach()
        # Refresh the existing storage on a reload. Captured graphs retain its address.
        packed = pack_mlp_weight(weight)
        if hasattr(layer, "mlp_packed"):
            layer.mlp_packed.copy_(packed)
            return
        layer.register_buffer("mlp_packed", packed, persistent=False)
        table = gelu_table(weight.device) if layer.bias is not None else None
        layer.register_buffer("mlp_gelu", table, persistent=False)


class _PackedFC2Method(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.flydsl.fc2_gfx1201 import pack_fc2_weight

        super().process_weights_after_loading(layer)
        packed = pack_fc2_weight(layer.weight.detach())
        if hasattr(layer, "fc2_packed"):
            layer.fc2_packed.copy_(packed)
        else:
            layer.register_buffer("fc2_packed", packed, persistent=False)


def _fc2_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor,
) -> torch.Tensor:
    from aiter.ops.flydsl.fc2_gfx1201 import fc2_residual

    # Keep the graph signature independent of row count. Both paths own the
    # residual add, including small decode batches outside the FC2 row range.
    if x.is_contiguous() and residual.is_contiguous():
        out = fc2_residual(x.flatten(0, -2), packed, residual.flatten(0, -2), bias)
        if out is not None:
            return out.view_as(residual)
    return F.linear(x, weight, bias) + residual


def _fc2_residual_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor,
) -> torch.Tensor:
    return residual.new_empty(residual.shape)


def enable_flydsl_mlp(
    layer: torch.nn.Module, *, vision: bool, fc2: torch.nn.Module | None = None
) -> None:
    """Opt in only for unsharded BF16 layers without adapters or quantization."""
    if not envs.VLLM_ROCM_USE_FLYDSL_MLP or not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201() or envs.VLLM_BATCH_INVARIANT:
        return
    config = get_current_vllm_config()
    if (
        config.lora_config is not None
        or config.parallel_config.tensor_parallel_size != 1
        or type(layer.quant_method) is not UnquantizedLinearMethod
        or layer.weight.dtype != torch.bfloat16
        or layer.weight.shape != ((4096, 1024) if vision else (12288, 2048))
        or (layer.bias is not None) != vision
    ):
        return
    try:
        from aiter.ops.flydsl.mlp_gfx1201 import (
            gelu_table,  # noqa: F401
            mlp_projection,  # noqa: F401
            pack_mlp_weight,  # noqa: F401
        )
    except ImportError:
        logger.warning_once("FlyDSL MLP unavailable. Keeping the standard Qwen MLP.")
        return
    if not hasattr(torch.ops.vllm, "rocm_flydsl_mlp"):
        direct_register_custom_op(
            op_name="rocm_flydsl_mlp",
            op_func=_mlp,
            mutates_args=[],
            fake_impl=_mlp_fake,
        )
    layer.quant_method = _PackedMLPMethod()
    logger.info_once(
        "Enabled gfx1201 FlyDSL MLP for %s", "vision" if vision else "text"
    )

    if fc2 is None or not envs.VLLM_ROCM_USE_FLYDSL_FC2:
        return
    # Pipeline stages exchange separate hidden states and residuals.
    if (
        config.parallel_config.pipeline_parallel_size != 1
        or config.speculative_config is not None
        or type(fc2.quant_method) is not UnquantizedLinearMethod
        or fc2.weight.dtype != torch.bfloat16
        or fc2.weight.shape != ((1024, 4096) if vision else (2048, 6144))
        or (fc2.bias is not None) != vision
    ):
        return
    try:
        from aiter.ops.flydsl.fc2_gfx1201 import (
            fc2_residual,  # noqa: F401
            pack_fc2_weight,  # noqa: F401
        )
    except ImportError:
        logger.warning_once("FlyDSL FC2 unavailable. Keeping the standard FC2.")
        return
    if not hasattr(torch.ops.vllm, "rocm_flydsl_fc2_residual"):
        direct_register_custom_op(
            op_name="rocm_flydsl_fc2_residual",
            op_func=_fc2_residual,
            mutates_args=[],
            fake_impl=_fc2_residual_fake,
        )
    fc2.quant_method = _PackedFC2Method()
    logger.info_once(
        "Enabled gfx1201 FlyDSL FC2 for %s", "vision" if vision else "text"
    )
