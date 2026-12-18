# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed Qwen GDN inference on gfx1201 with direct recurrent state updates."""

from typing import TYPE_CHECKING

import torch

from vllm import envs

from .chunk import _try_gdn_prefix, _try_gdn_wy
from .chunk_delta_h import _state_jit
from .chunk_o import _output_jit
from .fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update_kernel
from .utils import FLA_CHUNK_SIZE

if TYPE_CHECKING:
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


def try_mixed_gdn(
    packed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    pool: torch.Tensor,
    out: torch.Tensor,
    meta: "GDNAttentionMetadata",
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> bool:
    """Consume decode-first rows and a prepared prefill tail, or decline before mutation.

    As in the standard split path, the scheduler owns the index values and
    supplies an exclusive writable page for each active sequence.
    """
    d, m, n = meta.num_decode_tokens, meta.num_prefills, meta.num_actual_tokens
    if not (
        torch.version.hip
        and torch.is_inference_mode_enabled()
        and envs.VLLM_ROCM_USE_FLYDSL_GDN
        and envs.VLLM_ROCM_USE_FLYDSL_GDN_WY
        and meta.spec_sequence_masks is None
        and meta.checkpoint is None
        and 0 < d == meta.num_decodes
        and m > 0
        and 64 <= n - d <= 8192
        and n <= 8192
        and FLA_CHUNK_SIZE == 64
        and k.is_cuda
        and torch.cuda.get_device_properties(k.device).gcnArchName.split(":")[0]
        == "gfx1201"
    ):
        return False

    ids, prefill_ids = meta.non_spec_state_indices_tensor, meta.prefill_state_indices
    valid = meta.prefill_has_initial_state
    all_cu, cu = meta.non_spec_query_start_loc, meta.prefill_query_start_loc
    ci, co = meta.chunk_indices, meta.chunk_offsets
    if (
        ids is None
        or prefill_ids is None
        or valid is None
        or all_cu is None
        or cu is None
        or ci is None
        or co is None
    ):
        return False
    if not (
        all(
            t.device == k.device
            for t in (
                packed,
                a,
                b,
                a_log,
                dt_bias,
                pool,
                out,
                q,
                v,
                g,
                beta,
                ids,
                prefill_ids,
                valid,
                all_cu,
                cu,
                ci,
                co,
            )
        )
        and q.shape == k.shape == v.shape == (1, n - d, 16, 128)
        and all(
            t.is_contiguous()
            for t in (
                q,
                k,
                v,
                g,
                beta,
                a_log,
                dt_bias,
                out,
                cu,
                ci,
                co,
                all_cu,
                ids,
                prefill_ids,
                valid,
            )
        )
        and all(
            t.dtype == torch.bfloat16 for t in (q, k, v, packed, a, b, dt_bias, out)
        )
        and packed.shape in ((n, 6144), (d, 6144))
        and packed.stride(1) == 1
        and a.shape == b.shape == (n, 16)
        and a.stride(1) == b.stride(1) == 1
        and a_log.shape == dt_bias.shape == (16,)
        and a_log.dtype == torch.float32
        and pool.ndim == 4
        and pool.shape[1:] == (16, 128, 128)
        and pool.dtype == torch.float32
        and pool.stride()[1:] == (16384, 128, 1)
        and pool.stride(0) >= 262144
        and out.ndim == 3
        and out.shape[0] >= n
        and out.shape[1:] == (16, 128)
        and ids.shape == (d + m,)
        and prefill_ids.shape == valid.shape == (m,)
        and valid.dtype == torch.bool
        and ids.dtype == prefill_ids.dtype == torch.int32
        and cu.shape == co.shape == (m + 1,)
        and all_cu.shape == (d + m + 1,)
        and cu.dtype == all_cu.dtype == torch.int32
        and co.dtype in (torch.int32, torch.int64)
    ):
        return False

    prefix = _try_gdn_prefix(k, g, beta, cu, ci)
    if prefix is None:
        return False
    scan, matrix = prefix
    wy = _try_gdn_wy(matrix, k, v, scan, beta, cu, ci)
    if wy is None:
        return False
    w, u = wy
    h = k.new_empty((1, len(ci), 16, 128, 128))
    residual = torch.empty_like(u)
    scale = 128**-0.5

    # Both launches mutate the same pool on disjoint pages. Never autotune
    # with live state or retry through the standard path after this point.
    fused_sigmoid_gating_delta_rule_update_kernel[(1, 2, d * 16)](
        A_log=a_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        beta=1.0,
        threshold=20.0,
        q=packed,
        k=packed[:, 2048:],
        v=packed[:, 4096:],
        o=out,
        h0=pool,
        ht=pool,
        cu_seqlens=all_cu,
        ssm_state_indices=ids,
        num_accepted_tokens=None,
        scale=scale,
        N=d,
        T=d,
        B=1,
        H=16,
        HV=16,
        K=128,
        V=128,
        BK=128,
        BV=64,
        stride_init_state_token=pool.stride(0),
        stride_final_state_token=pool.stride(0),
        stride_indices_seq=1,
        stride_indices_tok=1,
        INPLACE_FINAL_STATE=True,
        USE_QK_L2NORM_IN_KERNEL=True,
        IS_KDA=False,
        QKV_STRIDE=packed.stride(0),
        A_STRIDE=a.stride(0),
        B_STRIDE=b.stride(0),
        num_warps=4,
        num_stages=3,
    )
    # Each workgroup owns 16 V rows for a (page, head) pair.
    _state_jit[(8, m * 16)](
        k=k,
        v=u,
        w=w,
        v_new=residual,
        g=scan,
        gk=None,
        h=h,
        h0=pool,
        ht=pool,
        cu_seqlens=cu,
        chunk_offsets=co,
        T=n - d,
        H=16,
        Hg=16,
        K=128,
        V=128,
        BT=64,
        BV=16,
        USE_G=True,
        USE_GK=False,
        USE_INITIAL_STATE=True,
        STORE_FINAL_STATE=True,
        SAVE_NEW_VALUE=True,
        IS_VARLEN=True,
        USE_EXP2=False,
        state_ids=prefill_ids,
        has_history=valid,
        PAGE_STRIDE=pool.stride(0),
        num_warps=4,
        num_stages=1,
    )
    # One workgroup covers all 128 output columns and computes QK once.
    _output_jit[(1, len(ci), 16)](
        q,
        k,
        residual,
        h,
        scan,
        out[d:n],
        cu,
        ci,
        scale,
        n - d,
        H=16,
        Hg=16,
        K=128,
        V=128,
        BT=64,
        BK=64,
        BV=128,
        USE_G=True,
        IS_VARLEN=True,
        num_warps=8,
        num_stages=1,
    )
    return True
