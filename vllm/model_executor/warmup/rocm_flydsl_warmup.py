# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prime the enabled Qwen3.5-2B FlyDSL launchers before graph capture."""

import os
from collections.abc import Callable
from functools import partial
from itertools import accumulate
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _i32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32)


def _bf16(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.bfloat16)


def _warm_vision(arch: str) -> None:
    from aiter.ops.flydsl import flydsl_flash_attn_varlen_qkv_rope_fwd

    # Representative short, shared-KV and long packs. Other tile choices
    # still compile on demand. Reuse the workspace across the samples.
    packs = [(1, 784), (3, 256), (3, 448), (3, 1024), (6, 448), (6, 2048)]
    if arch == "gfx1201":
        packs += [(3, 304), (3, 576), (3, 624), (3, 960), (3, 2048)]
        packs += [(16, 768), (24, 1024)]
    capacity = max(batch * length for batch, length in packs)
    qkv = _bf16(capacity, 3072)
    table = _bf16(capacity, 32)
    for batch, length in packs:
        rows = batch * length
        cu = torch.arange(0, rows + 1, length, dtype=torch.int32)
        flydsl_flash_attn_varlen_qkv_rope_fwd(
            qkv[:rows], 16, table[:rows], table[:rows], cu, length, 0.125
        )


def _warm_attention(layer, max_tokens: int, max_seqs: int) -> None:
    impl = layer.impl
    cache = layer.kv_cache
    if (
        cache.dtype != torch.bfloat16
        or cache.ndim != 4
        or cache.shape[1] != 2
        or cache.shape[3] != 512
        or impl._use_shuffle_kv
        or impl._shuffle_kv_layout
    ):
        return

    # Match the allocated cache's page size and strides. Repeated zero
    # pages are safe because attention only reads the KV tensors here.
    page = cache.shape[2]
    if not page or page % 16:
        return
    scratch = torch.empty_strided(
        (1, *cache.shape[1:]), cache.stride(), dtype=cache.dtype
    ).zero_()
    k, v = impl._split_kv_cache(scratch)
    scale = torch.ones(1, dtype=torch.float32)
    limit = min(max_tokens, 5632 if impl._flydsl_arch == "gfx1201" else 2048)
    steps = {min(limit, rows) for rows in (256, 2048, 4096, 5632)}
    q = _bf16(limit, 8, 256)
    out = torch.empty_like(q)
    # Decode, prefill, and one mixed step per packed-grid bucket.
    for batch in (1, 4, 6, 9):
        if batch > min(max_seqs, limit):
            continue
        for total in sorted(steps | {batch}):
            lengths = [1] * (batch - 1) + [total - batch + 1]
            longest = lengths[-1]
            blocks = (longest + page - 1) // page
            impl._flydsl_unified_attention(
                q[:total],
                k,
                v,
                out[:total],
                _i32(list(accumulate(lengths, initial=0))),
                longest,
                _i32(lengths),
                longest,
                impl.scale,
                True,
                (-1, -1),
                torch.zeros((batch, blocks), dtype=torch.int32),
                0.0,
                None,
                scale,
                scale,
                arch=impl._flydsl_arch,
            )


def _warm_gdn(max_tokens: int, max_seqs: int) -> None:
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        _try_gdn_prefix,
        _try_gdn_wy,
    )

    warm_wy = envs.VLLM_ROCM_USE_FLYDSL_GDN_WY
    # Above 4096 rows the WY launcher uses a separate LDS layout.
    sizes = [64]
    if warm_wy and max_tokens > 4096:
        sizes.append(min(max_tokens, 5632))
    for rows in sizes:
        k = _bf16(1, rows, 16, 128)
        gates = torch.zeros((1, rows, 16), dtype=torch.float32)
        cu = _i32([0, rows])
        chunks = _i32([[0, i] for i in range((rows + 63) // 64)])
        result = _try_gdn_prefix(k, gates, gates, cu, chunks)
        if result is not None and warm_wy:
            prefix, a = result
            _try_gdn_wy(a, k, k, prefix, gates, cu, chunks)

    if max_tokens < 1024 or max_seqs < 3:
        return
    # The 1024-row call primes the dynamic launcher for all non-fixed sizes.
    for rows in (1024, 2048, 4096):
        if rows <= max_tokens:
            _warm_gdn_conv(rows)


def _warm_gdn_conv(rows: int) -> None:
    try:
        from aiter.ops.flydsl.gdn_gfx1201 import gdn_conv_prep
    except ImportError:
        return
    # Conv1D mutates its history. Give each sequence a private scratch page
    # and one metadata entry per eight tokens, including partial tails.
    lengths = (1, rows // 2, rows - rows // 2 - 1)
    tiles = [(s, i) for s, n in enumerate(lengths) for i in range((n + 7) // 8)]
    seq, idx = zip(*tiles)
    b, a_gate = _bf16(rows, 32).chunk(2, dim=-1)
    state = torch.empty_strided(
        (4, 6144, 3), (589824, 1, 6144), dtype=torch.bfloat16
    ).zero_()
    gdn_conv_prep(
        _bf16(rows, 8192)[:, :6144],
        _bf16(6144, 4),
        state,
        _i32(list(accumulate(lengths, initial=0))),
        _i32([1, 2, 3]),
        torch.zeros(3, dtype=torch.bool),
        _i32(seq),
        _i32(idx),
        a_gate,
        b,
        torch.zeros(16, dtype=torch.float32),
        _bf16(16),
        1,
    )


def _warm_mlp(layer, vision: bool) -> None:
    from aiter.ops.flydsl.mlp_gfx1201 import mlp_projection

    # The vision launcher changes tiles above 2048 rows. Both compiled
    # functions must be materialized outside graph capture.
    for rows in (256, 2112) if vision else (551,):
        x = _bf16(rows, 1024 if vision else 2048)
        mlp_projection(x, layer.mlp_packed, layer.bias, layer.mlp_gelu)


def _warm_fc2(layer, vision: bool, max_tokens: int) -> None:
    from aiter.ops.flydsl.fc2_gfx1201 import fc2_residual

    # Vision rows are independent of the text scheduler budget.
    n, k = layer.weight.shape
    # On 28-WGP devices 551 and 2048 skip the narrow 64-row text tile.
    # A step in 641-768 rows primes it before graph capture.
    sizes = (256, 9216) if vision else (551, 641, 2048, 2049)
    for rows in sizes:
        if not vision and rows > max_tokens:
            continue
        out = fc2_residual(_bf16(rows, k), layer.fc2_packed, _bf16(rows, n), layer.bias)
        if out is None:
            logger.warning_once("FlyDSL FC2 warmup skipped for %d rows", rows)


def _target_matches(arch: str) -> bool:
    # On a mixed host FlyDSL's node-wide probe can select the other GPU.
    # Never compile a synthetic launch for a different target.
    try:
        from flydsl.runtime.device import get_rocm_arch
    except ImportError:
        return False
    try:
        target = get_rocm_arch()
    except RuntimeError:
        return False
    if target != arch:
        logger.warning_once(
            "Skipping FlyDSL warmup for %s. Check FLYDSL_GPU_ARCH.", arch
        )
        return False
    return True


def _warmup_arch(worker: "Worker") -> str | None:
    config = worker.vllm_config
    model = config.model_config
    text = model.hf_text_config
    if (
        model.dtype != torch.bfloat16
        or config.parallel_config.tensor_parallel_size != 1
        or getattr(text, "model_type", None) != "qwen3_5_text"
        or (
            text.hidden_size,
            text.num_attention_heads,
            text.num_key_value_heads,
            text.head_dim,
        )
        != (2048, 8, 2, 256)
    ):
        return None
    device = worker.device
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1201"):
        return None
    return arch


def set_flydsl_warmup_arch(worker: "Worker") -> None:
    # Profiling can already run the text MLP before kernel_warmup. Select
    # the worker's target as soon as its logical device has been resolved.
    if not (
        envs.VLLM_ROCM_USE_AITER
        or envs.VLLM_ROCM_USE_FLYDSL_GDN
        or envs.VLLM_ROCM_USE_FLYDSL_MLP
        or envs.VLLM_ROCM_AITER_FLYDSL_UNIFIED_ATTN == "1"
    ):
        return
    arch = _warmup_arch(worker)
    if arch is not None:
        os.environ.setdefault("FLYDSL_GPU_ARCH", arch)


@torch.inference_mode()
def rocm_flydsl_warmup(worker: "Worker") -> None:
    arch = _warmup_arch(worker)
    if arch is None:
        return
    device = worker.device
    budget = worker.scheduler_config
    max_tokens, max_seqs = budget.max_num_batched_tokens, budget.max_num_seqs
    launches: dict[str, Callable[[], None]] = {}
    for layer in worker.get_model().modules():
        if (
            getattr(layer, "use_aiter_vit_fused_attn", False)
            and layer.num_attention_heads_per_partition == 16
            and layer.hidden_size_per_attention_head == 64
        ):
            launches.setdefault("vision", partial(_warm_vision, arch))
        impl = getattr(layer, "impl", None)
        if getattr(impl, "_flydsl_unified_attention", None) is not None:
            launches.setdefault(
                "attention", partial(_warm_attention, layer, max_tokens, max_seqs)
            )
        if arch != "gfx1201":
            continue
        if (
            envs.VLLM_ROCM_USE_FLYDSL_GDN
            and getattr(layer, "num_k_heads", None) == 16
            and layer.num_v_heads == 16
            and layer.head_k_dim == layer.head_v_dim == 128
        ):
            launches.setdefault("gdn", partial(_warm_gdn, max_tokens, max_seqs))
        if envs.VLLM_ROCM_USE_FLYDSL_MLP and hasattr(layer, "mlp_packed"):
            vision = layer.mlp_gelu is not None
            name = "vision_mlp" if vision else "text_mlp"
            launches.setdefault(name, partial(_warm_mlp, layer, vision))
        if envs.VLLM_ROCM_USE_FLYDSL_FC2 and hasattr(layer, "fc2_packed"):
            vision = layer.bias is not None
            name = "vision_fc2" if vision else "text_fc2"
            launches.setdefault(name, partial(_warm_fc2, layer, vision, max_tokens))

    if not launches or not _target_matches(arch):
        return
    logger.info("FlyDSL warmup on %s requested for %s", arch, sorted(launches))
    with torch.cuda.device(device), torch.device(device):
        for launch in launches.values():
            launch()
