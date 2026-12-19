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


def enable_flydsl_mlp(layer: torch.nn.Module, *, vision: bool) -> None:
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
