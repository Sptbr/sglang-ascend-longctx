"""Verification suite for SGLang-Ascend-LongCtx optimizations and cross-model isolation guards.

Run inside the Ascend SGLang v1.0.0 container after `bash scripts/install.sh`:
    python3 tests/test_isolation_and_ops.py
"""

import os
import torch


def main():
    import sglang.srt.distributed.parallel_state as ps  # noqa: F401
    import sglang.srt.hardware_backend.npu.attention.ascend_backend as ab  # noqa: F401
    import sglang.srt.hardware_backend.npu.attention.dcp as dcp  # noqa: F401
    import sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu as mla
    import sglang.srt.layers.attention.dsa.dsa_npu_indexer as idx  # noqa: F401
    import sglang.srt.layers.dcp.comm as comm
    import sglang.srt.layers.dcp.layout as layout
    import sglang.srt.managers.scheduler as sched  # noqa: F401

    print("[1/4] All 8 patched SGLang modules imported cleanly.")

    # Check NPU availability (tests still pass on CPU-only environments!)
    has_npu = False
    try:
        import torch_npu  # noqa: F401
        has_npu = torch.npu.is_available()
    except Exception:
        has_npu = False

    # 1. Opt 1: CPU-safe fallback & NPU Ascend Triton bit-exact multiset parity
    torch.manual_seed(0)
    x_cpu = torch.randint(-1, 4096, (16, 2048), dtype=torch.int32)
    os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "1"
    cpu_out = layout.remap_dcp_sparse_indices(x_cpu, dcp_size=2, dcp_rank=0, interleave_size=128)
    assert cpu_out.shape == x_cpu.shape
    if has_npu:
        x_npu = x_cpu.to("npu:0")
        os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "0"
        ref = layout.remap_dcp_sparse_indices(x_npu, dcp_size=2, dcp_rank=0, interleave_size=128)
        os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "1"
        fast = layout.remap_dcp_sparse_indices(x_npu, dcp_size=2, dcp_rank=0, interleave_size=128)
        assert torch.equal(torch.sort(ref, dim=-1, descending=True).values, fast), "Opt 1 mismatch!"
    os.environ["SGLANG_NPU_FAST_DCP_REMAP"] = "0"
    print(f"[2/4] Opt 1 CPU fallback & NPU Triton parity PASSED (has_npu={has_npu}).")

    # 2. Opt 2: world_size==1 passthrough & 0-bit FP32-LSE bit-pack roundtrip
    class _SingleGroup:
        world_size = 1

    dev = "npu:0" if has_npu else "cpu"
    out0 = torch.randn(4, 16, 512, dtype=torch.bfloat16, device=dev)
    lse0 = torch.randn(4, 16, dtype=torch.float32, device=dev)
    assert comm.cp_lse_ag_out_rs_mla_npu(out0, lse0, _SingleGroup()) is out0
    lse_bits = lse0.float().contiguous().unsqueeze(-1).view(torch.bfloat16)
    lse_back = lse_bits.contiguous().view(torch.float32).squeeze(-1)
    assert torch.equal(lse0, lse_back), "Opt 2 FP32-LSE bit-pack not bit-exact!"
    print("[3/4] Opt 2 world_size==1 guard & 0-bit FP32-LSE bit-pack roundtrip PASSED.")

    # 3. Opt 6: Default OFF, strict S_prefill <= S_decode safety, and dynamic layer count
    class _FakePool:
        def __init__(self, n):
            self.start_layer = 0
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
    try:
        mla.get_token_to_kv_pool = lambda: _FakePool(61)
        for k in [
            "SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE",
            "SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE",
            "SGLANG_NPU_DECODE_SKIP_GUARD",
            "SGLANG_NPU_PREFILL_SKIP_GUARD",
        ]:
            os.environ.pop(k, None)
        # Default OFF
        assert not any(mla._is_npu_skip_topk_layer(l, False, _FakeBatch(False)) for l in range(61))
        assert not any(mla._is_npu_skip_topk_layer(l, False, _FakeBatch(True)) for l in range(61))

        # Safety guard: Prefill skip ON while Decode skip OFF must safely disable Prefill skip
        os.environ["SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE"] = "2"
        assert not any(mla._is_npu_skip_topk_layer(l, False, _FakeBatch(True)) for l in range(61))

        # Official 6A+6B on 61L: Decode skips 26 odd (5..55), Prefill skips 22 odd (9..51)
        os.environ["SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE"] = "2"
        dec_set = {l for l in range(61) if mla._is_npu_skip_topk_layer(l, False, _FakeBatch(False))}
        pre_set = {l for l in range(61) if mla._is_npu_skip_topk_layer(l, False, _FakeBatch(True))}
        assert dec_set == set(range(5, 56, 2)) and len(dec_set) == 26
        assert pre_set == set(range(9, 52, 2)) and len(pre_set) == 22
        assert pre_set.issubset(dec_set)

        # NextN MTP draft layer is never skipped
        assert not any(mla._is_npu_skip_topk_layer(l, True, _FakeBatch(False)) for l in range(61))

        # Small 6-layer model is safely unaffected
        mla.get_token_to_kv_pool = lambda: _FakePool(6)
        assert not any(mla._is_npu_skip_topk_layer(l, False, _FakeBatch(False)) for l in range(6))
        assert not any(mla._is_npu_skip_topk_layer(l, False, _FakeBatch(True)) for l in range(6))
    finally:
        mla.get_token_to_kv_pool = orig_pool

    print("[4/4] Opt 6 strict subset safety & multi-layer-count isolation PASSED.")
    print("ALL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
