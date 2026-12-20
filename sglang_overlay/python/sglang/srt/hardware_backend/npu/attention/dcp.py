"""Ascend collectives and LSE merge for MLA decode context parallelism."""

from __future__ import annotations

import os

import torch

from sglang.srt.distributed.parallel_state import get_dcp_peer_group
from sglang.srt.layers.attention.dsa.dsa_token_shard import dsa_token_shard_enabled
from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
    plan_dsa_token_shard,
)
from sglang.srt.layers.dcp.comm import (
    cp_lse_ag_out_rs_mla_npu,
    dcp_a2a_lse_reduce,
)
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

_DCP_PREFILL_MISSING = object()


def get_mla_dcp_backend(backend):
    """Find the full-attention backend behind TBO and hybrid dispatchers."""
    return getattr(backend, "full_attn_backend", backend)


def forward_mla_attention_npu(
    module,
    backend,
    forward_batch,
    q_nope_out,
    k_nope,
    q_pe,
    k_pe,
    **attn_kwargs,
):
    """Run local attention, merge DCP partials, and restore this TP rank's heads.

    Device-specific arguments stay with the caller. DSA retains its Ascend
    attention-update merge; dense MLA retains the compact Triton A2A merge.
    """
    use_dcp = backend.uses_dcp_partial_attention(forward_batch)
    dcp_prefill_plan = get_dcp_prefill_token_shard_plan(forward_batch, backend) if use_dcp else None
    if dcp_prefill_plan is not None:
        if module.attn_mqa_for_dsa_token_shard is None:
            raise RuntimeError(
                "DCP prefill token-shard planned this forward, but attn_mqa_for_dsa_token_shard is None"
            )
        attn = module.attn_mqa_for_dsa_token_shard
    else:
        attn = module.attn_mqa_for_dcp_decode if use_dcp else module.attn_mqa
    if use_dcp:
        attn_kwargs["return_softmax_lse"] = True
    attn_output = attn(
        q_nope_out,
        k_nope,
        k_nope,
        forward_batch,
        q_rope=q_pe,
        k_rope=k_pe,
        **attn_kwargs,
    )
    if use_dcp:
        attn_output, lse = attn_output
        if dcp_prefill_plan is not None:
            peer_ws = get_dcp_peer_group().world_size
            total_heads = module.num_local_heads * peer_ws * backend.dcp_size
        else:
            total_heads = module.num_local_heads * backend.dcp_size
        attn_output = attn_output.view(
            -1,
            total_heads,
            module.kv_lora_rank,
        )
        if backend.use_dsa:
            attn_output = cp_lse_ag_out_rs_mla_npu(
                attn_output, lse, get_parallel().dcp_group
            )
        else:
            attn_output = dcp_a2a_lse_reduce(
                attn_output,
                lse,
                get_parallel().dcp_group,
                is_lse_base_on_e=True,
                comm_backend="a2a",
            )
        if dcp_prefill_plan is not None:
            orig_rows = forward_batch._npu_dcp_prefill_orig_rows
            attn_output = dcp_peer_restore_tokens(attn_output, dcp_prefill_plan, orig_rows)
    return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)


def get_dcp_prefill_token_shard_plan(forward_batch, backend):
    """Return a DsaTokenShardPlan across orthogonal DCP peer groups during extend."""
    if os.environ.get("SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD", "0") != "1":
        return None
    cached = getattr(forward_batch, "_npu_dcp_prefill_shard_plan", _DCP_PREFILL_MISSING)
    if cached is not _DCP_PREFILL_MISSING:
        return cached
    plan = None
    peer_group = get_dcp_peer_group()
    parallel = get_parallel()
    if (
        peer_group is not None
        and peer_group.world_size > 1
        and peer_group.world_size * backend.dcp_size == parallel.attn_tp_size
        and dsa_token_shard_enabled()
        and backend.uses_dcp_partial_attention(forward_batch)
        and backend.use_dsa
        and not backend.is_draft_worker
        and not get_attn_tp_context().input_scattered
        and forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        and forward_batch.extend_seq_lens_cpu is not None
        and forward_batch.extend_prefix_lens_cpu is not None
    ):
        extend_lens = forward_batch.extend_seq_lens_cpu
        prefix_lens = forward_batch.extend_prefix_lens_cpu
        total_toks = sum(extend_lens)
        if total_toks >= max(64, peer_group.world_size):
            cand = plan_dsa_token_shard(
                extend_lens,
                [p + e for p, e in zip(prefix_lens, extend_lens)],
                peer_group.world_size,
                peer_group.rank_in_group,
            )
            # Refuse batches padded past the peer-group plan (e.g. attention-DP MAX_LEN padding).
            num_rows = (
                forward_batch.input_ids.shape[0]
                if getattr(forward_batch, "input_ids", None) is not None
                else total_toks
            )
            if num_rows <= cand.num_tokens_pad:
                plan = cand
    forward_batch._npu_dcp_prefill_shard_plan = plan
    return plan


def dcp_peer_restore_tokens(out: torch.Tensor, plan, orig_rows: int) -> torch.Tensor:
    """[rows, G * H_local, D] -> [orig_rows, H_local, D] via all_to_all across _DCP_PEER."""
    peer_group = get_dcp_peer_group()
    G = peer_group.world_size
    rows, GH, D = out.shape
    H = GH // G
    send = out.view(rows, G, H, D).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    peer_group.all_to_all_single(recv, send)
    restored = recv.view(G * rows, H, D)[:plan.num_tokens]
    if orig_rows > plan.num_tokens:
        restored = torch.cat(
            [restored, restored.new_zeros((orig_rows - plan.num_tokens, H, D))], dim=0
        )
    return restored.contiguous()


def dcp_peer_slice_topk(topk: torch.Tensor, plan) -> torch.Tensor:
    """Slice [T, K] -> [rows, K] for this DCP peer group (padding with -1)."""
    K = topk.shape[-1]
    start, end = plan.local_start, plan.local_end
    num_real = max(0, end - start)
    if num_real == plan.rows:
        return topk[start : start + plan.rows].contiguous()
    out = torch.full((plan.rows, K), -1, dtype=topk.dtype, device=topk.device)
    if num_real > 0:
        out[:num_real] = topk[start:end]
    return out


def dcp_peer_redistribute_q_pair(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    plan,
):
    """Fuse q_nope [T, H, D_nope] and q_pe [T, H, D_pe] into ONE _DCP_PEER all_to_all_single."""
    d_nope = q_nope.shape[2]
    d_pe = q_pe.shape[2]
    comb = torch.cat([q_nope[:plan.num_tokens], q_pe[:plan.num_tokens]], dim=-1)
    peer_group = get_dcp_peer_group()
    G = peer_group.world_size
    H = comb.shape[1]
    rows = plan.rows
    pad = G * rows - plan.num_tokens
    if pad > 0:
        comb = torch.cat([comb, comb.new_zeros((pad, H, d_nope + d_pe))], dim=0)
    send = comb.view(G, rows, H, d_nope + d_pe).contiguous()
    del comb
    recv = torch.empty_like(send)
    peer_group.all_to_all_single(recv, send)
    del send
    recv = recv.transpose(0, 1).contiguous().view(rows, G * H, d_nope + d_pe)
    out_nope, out_pe = recv.split([d_nope, d_pe], dim=-1)
    return out_nope, out_pe
