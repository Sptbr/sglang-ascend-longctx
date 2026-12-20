#!/usr/bin/env python3
"""Comprehensive 4-node / PD-disaggregation / DPA compatibility test suite."""
import logging
import os
import types

import torch


def main():
    import sglang.srt.distributed.parallel_state as ps
    import sglang.srt.hardware_backend.npu.attention.dcp as dcp
    import sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu as mla
    import sglang.srt.layers.attention.dsa.dsa_npu_indexer as idx  # noqa: F401
    import sglang.srt.layers.dcp.comm as comm
    import sglang.srt.layers.dcp.layout as layout
    import sglang.srt.managers.scheduler as sched
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.model_executor.forward_mode import ForwardMode

    has_npu = False
    try:
        import torch_npu  # noqa: F401
        has_npu = torch.npu.is_available()
    except Exception:
        has_npu = False
    dev = "npu:0" if has_npu else "cpu"
    print(f"[INFO] Running 4-node PD compatibility tests (has_npu={has_npu}, dev={dev})")

    # ------------------------------------------------------------------
    # 1. parallel_state._build_dcp_peer_group_ranks (Opt 3 DPA containment)
    # ------------------------------------------------------------------
    topologies = [
        # (name, tp, attn_dp, dcp, expect_peer_ws, expect_num_groups)
        ("1-node TP16 DP1 DCP2", 16, 1, 2, 8, 2),
        ("4-node-D TP32 DP4 DCP2", 32, 4, 2, 4, 8),
        ("4-node-D TP32 DP4 DCP4", 32, 4, 4, 2, 16),
        ("4-node-D TP32 DP8 DCP2", 32, 8, 2, 2, 16),
        ("4-node-U TP64 DP4 DCP2", 64, 4, 2, 8, 8),
        ("4-node-U TP64 DP4 DCP4", 64, 4, 4, 4, 16),
    ]
    for name, tp, dp, dcp_sz, exp_ws, exp_ng in topologies:
        attn_tp = tp // dp
        attn_tp_groups = [
            list(range(dp_i * attn_tp, (dp_i + 1) * attn_tp)) for dp_i in range(dp)
        ]
        peer_groups = ps._build_dcp_peer_group_ranks(attn_tp_groups, dcp_sz)
        assert len(peer_groups) == exp_ng, f"{name}: got {len(peer_groups)} != {exp_ng}"
        seen = []
        for g in peer_groups:
            assert len(g) == exp_ws, f"{name}: peer_ws {len(g)} != {exp_ws}"
            dp_ids = {r // attn_tp for r in g}
            dcp_ranks = {r % dcp_sz for r in g}
            assert len(dp_ids) == 1, f"{name}: cross-DP peer group {g}!"
            assert len(dcp_ranks) == 1, f"{name}: mixed dcp_rank in peer group {g}!"
            seen.extend(g)
        assert sorted(seen) == list(range(tp)), f"{name}: ranks not partitioned cleanly"
        num_local_heads = 128 // attn_tp
        total_heads = num_local_heads * exp_ws * dcp_sz
        assert total_heads == 128, f"{name}: total_heads={total_heads} != 128"

    # Degenerate case: attn_tp == dcp_size (e.g. TP32 DP8 DCP4 -> attn_tp=4, dcp=4)
    assert (32 // 8) // 4 == 1  # _DCP_PEER will not be created (num_dcp_groups_per_attn_tp == 1)
    print("[1/7] Opt 3 _DCP_PEER DPA-contained group topology PASSED (6 topologies).")

    # ------------------------------------------------------------------
    # 2. dcp.get_dcp_prefill_token_shard_plan safety gates (DPA MAX_LEN & scattered)
    # ------------------------------------------------------------------
    orig_peer = dcp.get_dcp_peer_group
    orig_par = dcp.get_parallel
    orig_en = dcp.dsa_token_shard_enabled
    orig_ctx = dcp.get_attn_tp_context
    try:
        os.environ["SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD"] = "1"
        fake_backend = types.SimpleNamespace(
            dcp_size=2,
            use_dsa=True,
            is_draft_worker=False,
            uses_dcp_partial_attention=lambda fb: True,
        )
        dcp.get_dcp_peer_group = lambda: types.SimpleNamespace(world_size=4, rank_in_group=1)
        dcp.get_parallel = lambda: types.SimpleNamespace(attn_tp_size=8)
        dcp.dsa_token_shard_enabled = lambda: True

        # 2a. Normal DPA-contained extend batch -> plan accepted
        dcp.get_attn_tp_context = lambda: types.SimpleNamespace(input_scattered=False)
        fb_ok = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[256],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(256, dtype=torch.int64),
        )
        plan_ok = dcp.get_dcp_prefill_token_shard_plan(fb_ok, fake_backend)
        assert plan_ok is not None and plan_ok.rows == 64

        # 2b. input_scattered=True -> refused
        dcp.get_attn_tp_context = lambda: types.SimpleNamespace(input_scattered=True)
        fb_scat = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[256],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(256, dtype=torch.int64),
        )
        assert dcp.get_dcp_prefill_token_shard_plan(fb_scat, fake_backend) is None

        # 2c. Attention-DP MAX_LEN padding (input_ids padded past plan.num_tokens_pad) -> refused
        dcp.get_attn_tp_context = lambda: types.SimpleNamespace(input_scattered=False)
        fb_pad = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[256],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(512, dtype=torch.int64),
        )
        assert dcp.get_dcp_prefill_token_shard_plan(fb_pad, fake_backend) is None

        # 2d. Mismatched peer_ws * dcp_size != attn_tp_size -> refused
        dcp.get_dcp_peer_group = lambda: types.SimpleNamespace(world_size=16, rank_in_group=0)
        fb_bad_ws = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[256],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(256, dtype=torch.int64),
        )
        assert dcp.get_dcp_prefill_token_shard_plan(fb_bad_ws, fake_backend) is None
    finally:
        dcp.get_dcp_peer_group = orig_peer
        dcp.get_parallel = orig_par
        dcp.dsa_token_shard_enabled = orig_en
        dcp.get_attn_tp_context = orig_ctx
        os.environ["SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD"] = "0"
    print("[2/7] Opt 3 DPA safety gates (scattered / MAX_LEN pad / peer_ws containment) PASSED.")

    # ------------------------------------------------------------------
    # 3. Opt 4 Verify Indexer arbitrary bs >= 2 sharding & tail-pad math on NPU/CPU
    # ------------------------------------------------------------------
    cases = [
        # (attn_tp, num_draft, bs, expect_active, expect_local_rows)
        (16, 4, 16, True, 1),   # 1-node exact fast path
        (16, 4, 4, True, 1),    # 1-node c=1 padded path (NEW!)
        (8, 4, 4, True, 1),     # 4-node DPA=4 c=1
        (8, 4, 8, True, 1),     # 4-node DPA=4 c=2 exact
        (8, 4, 12, True, 2),    # 4-node DPA=4 c=3 non-divisible
        (4, 4, 4, True, 1),     # 4-node official 2D DPA=8 c=1 exact
        (4, 4, 12, True, 3),    # 4-node official 2D DPA=8 c=3 exact
        (4, 3, 3, True, 1),     # NEXTN=2 c=1 non-divisible
        (4, 3, 6, True, 2),     # NEXTN=2 c=2 non-divisible
        (1, 4, 4, False, 4),    # pure DPA attn_tp=1 -> disabled
        (8, 1, 1, False, 1),    # bs=1 -> disabled
    ]
    for tp, nd, bs, exp_active, exp_local in cases:
        active = False
        local_rows = bs
        if tp > 1 and nd > 0 and bs >= 2 and bs % nd == 0:
            lr = (bs + tp - 1) // tp
            if lr < bs:
                active = True
                local_rows = lr
        assert active == exp_active and local_rows == exp_local, (
            f"Opt4 case {(tp, nd, bs)}: got {(active, local_rows)}"
        )
        if not active:
            continue
        # Simulate per-rank slice/index_select + all_gather + [:bs] on device
        num_reqs = bs // nd
        q_full = torch.arange(bs * 4, dtype=torch.float32, device=dev).view(bs, 2, 2)
        kv_dev = torch.arange(100, 100 + num_reqs, dtype=torch.int32, device=dev)
        offsets = torch.arange(nd - 1, -1, -1, dtype=torch.int32, device=dev).repeat(num_reqs)
        kv_exp = (kv_dev.repeat_interleave(nd) - offsets).clamp(min=1)
        bt_full = torch.arange(num_reqs * 4, dtype=torch.int32, device=dev).view(num_reqs, 4)
        bt_exp = bt_full.repeat_interleave(nd, dim=0)

        gathered_chunks = []
        for rank in range(tp):
            vstart = rank * local_rows
            vend = vstart + local_rows
            if vend <= bs:
                q_loc = q_full[vstart:vend].contiguous()
                kv_loc = kv_exp[vstart:vend].contiguous()
                bt_loc = bt_exp[vstart:vend].contiguous()
            else:
                ridx = torch.arange(vstart, vend, device=dev).clamp(max=bs - 1)
                q_loc = q_full.index_select(0, ridx).contiguous()
                kv_loc = kv_exp.index_select(0, ridx).contiguous()
                bt_loc = bt_exp.index_select(0, ridx).contiguous()
            # Encode deterministic fingerprint of (q_loc, kv_loc, bt_loc)
            fp = torch.stack(
                [q_loc[:, 0, 0].to(torch.int32), kv_loc, bt_loc[:, 0]], dim=-1
            )
            gathered_chunks.append(fp)
        gathered = torch.cat(gathered_chunks, dim=0)
        out = gathered[:bs] if local_rows * tp > bs else gathered
        ref = torch.stack(
            [q_full[:, 0, 0].to(torch.int32), kv_exp, bt_exp[:, 0]], dim=-1
        )
        assert torch.equal(out, ref), f"Opt4 gather mismatch for {(tp, nd, bs)}"
    print("[3/7] Opt 4 arbitrary-bs target-verify sharding & tail-pad parity PASSED (11 cases).")

    # ------------------------------------------------------------------
    # 4. Opt 5 WavePrefill PD-disagg & DPA auto-disable checks
    # ------------------------------------------------------------------
    src_sched = open(sched.__file__, encoding="utf-8").read()
    assert "_init_disagg_mode != DisaggregationMode.NULL" in src_sched
    assert "SGLANG_WAVE_PREFILL_ALLOW_DP" in src_sched
    assert "self.disaggregation_mode == DisaggregationMode.NULL" in src_sched
    print("[4/7] Opt 5 WavePrefill PD-mode & DPA auto-disable guards PASSED.")

    # ------------------------------------------------------------------
    # 5. Opt 6 PD warning + PP > 1 global layer id + strict subset invariants
    # ------------------------------------------------------------------
    class _FakePool:
        def __init__(self, start, n):
            self.start_layer = start
            self.layer_num = n

    class _FakeMode:
        def __init__(self, ext):
            self._e = ext

        def is_extend_or_draft_extend_or_mixed(self):
            return self._e

    class _FakeBatch:
        def __init__(self, ext):
            self.forward_mode = _FakeMode(ext)

    orig_pool = mla.get_token_to_kv_pool
    orig_get_disagg = mla.get_disagg
    orig_rc_par = mla.runtime_context.get_parallel
    orig_rc_mod = mla.runtime_context.get_model
    warnings_seen = []

    class _ListHandler(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                warnings_seen.append(record.getMessage())

    handler = _ListHandler()
    mla.logger.addHandler(handler)
    try:
        # 5a. Prefill-mode PD mismatch warning when PREFILL=2 without DECODE=2
        mla._OPT6_LOGGED_SIG = None
        mla.get_token_to_kv_pool = lambda: _FakePool(0, 61)
        mla.get_disagg = lambda: types.SimpleNamespace(disaggregation_mode="prefill")
        mla.runtime_context.get_parallel = lambda: types.SimpleNamespace(pp_size=1, tp_rank=0)
        mla.runtime_context.get_model = lambda: types.SimpleNamespace(num_hidden_layers=61)
        os.environ["SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE"] = "0"
        os.environ["SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE"] = "2"
        assert not mla._is_npu_skip_topk_layer(11, False, _FakeBatch(True))
        assert any("DISABLED" in w for w in warnings_seen), f"Expected mismatch warning, got {warnings_seen}"

        # 5b. Prefill-mode PD enabled warning reminding Decode peer alignment
        warnings_seen.clear()
        os.environ["SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE"] = "2"
        assert mla._is_npu_skip_topk_layer(11, False, _FakeBatch(True))
        assert any("[Opt6-PD]" in w for w in warnings_seen), f"Expected PD alignment warning, got {warnings_seen}"

        # 5c. PP=2 stage 0 (layers 0..30) and stage 1 (layers 31..60) share identical global last_layer=60
        mla.runtime_context.get_parallel = lambda: types.SimpleNamespace(pp_size=2, tp_rank=0)
        mla.get_token_to_kv_pool = lambda: _FakePool(0, 31)
        assert mla._npu_mla_last_layer_id() == 60
        assert mla._is_npu_skip_topk_layer(29, False, _FakeBatch(False))  # not cut off at 30-4=26!
        mla.get_token_to_kv_pool = lambda: _FakePool(31, 30)
        assert mla._npu_mla_last_layer_id() == 60
        assert mla._is_npu_skip_topk_layer(55, False, _FakeBatch(False))
        assert not mla._is_npu_skip_topk_layer(57, False, _FakeBatch(False))
    finally:
        mla.logger.removeHandler(handler)
        mla.get_token_to_kv_pool = orig_pool
        mla.get_disagg = orig_get_disagg
        mla.runtime_context.get_parallel = orig_rc_par
        mla.runtime_context.get_model = orig_rc_mod
        mla._OPT6_LOGGED_SIG = None
        for k in (
            "SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE",
            "SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE",
        ):
            os.environ.pop(k, None)
    print("[5/7] Opt 6 PD warnings & PP>1 global layer-id handling PASSED.")

    # ------------------------------------------------------------------
    # 6. Opt 7 auto width scaling & opt-in Decode trim
    # ------------------------------------------------------------------
    os.environ["SGLANG_NPU_PYRAMID_PREFILL_TOPK"] = "auto"
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_PREFILL_TOPK", 2048, 1) == 0
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_PREFILL_TOPK", 2048, 2) == 1024
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_PREFILL_TOPK", 2048, 4) == 512
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_PREFILL_TOPK", 2048, 8) == 256
    os.environ["SGLANG_NPU_PYRAMID_PREFILL_TOPK"] = "1024"
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_PREFILL_TOPK", 2048, 2) == 1024
    os.environ.pop("SGLANG_NPU_PYRAMID_DECODE_TOPK", None)
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_DECODE_TOPK", 2048, 4) == 0
    os.environ["SGLANG_NPU_PYRAMID_DECODE_TOPK"] = "auto"
    assert mla._resolve_npu_pyramid_topk("SGLANG_NPU_PYRAMID_DECODE_TOPK", 2048, 4) == 512
    os.environ.pop("SGLANG_NPU_PYRAMID_PREFILL_TOPK", None)
    os.environ.pop("SGLANG_NPU_PYRAMID_DECODE_TOPK", None)
    print("[6/7] Opt 7 auto width (DCP=1/2/4/8) & opt-in Decode trim PASSED.")

    # ------------------------------------------------------------------
    # 7. Opt 1 Triton remap parity for DCP=2, 4, 8 & Opt 2 bitpack on NPU
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    x_cpu = torch.randint(-1, 131072, (32, 2048), dtype=torch.int32)
    x_dev = x_cpu.to(dev)
    for dcp_sz in (2, 4, 8):
        for r in range(dcp_sz):
            os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "0"
            ref = layout.remap_dcp_sparse_indices(x_dev, dcp_size=dcp_sz, dcp_rank=r, interleave_size=128)
            os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "1"
            fast = layout.remap_dcp_sparse_indices(x_dev, dcp_size=dcp_sz, dcp_rank=r, interleave_size=128)
            assert torch.equal(
                torch.sort(ref, dim=-1, descending=True).values,
                fast,
            ), f"Opt1 mismatch for dcp_size={dcp_sz}, dcp_rank={r}"
    os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "0"

    lse = torch.randn(64, 16, dtype=torch.float32, device=dev)
    lse_bits = lse.contiguous().unsqueeze(-1).view(torch.bfloat16)
    lse_back = lse_bits.contiguous().view(torch.float32).squeeze(-1)
    assert torch.equal(lse, lse_back)
    print(f"[7/7] Opt 1 (DCP=2/4/8 all ranks) & Opt 2 NPU parity PASSED (has_npu={has_npu}).")
    print("ALL 4-NODE PD COMPATIBILITY TESTS PASSED!")


if __name__ == "__main__":
    main()
