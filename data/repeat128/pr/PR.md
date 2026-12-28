## Motivation

On Ascend, DeepSeek-V3.2 frequently got stuck repeating the first few characters of the answer on 128K requests. Disabling decode graphs with NEXTN still enabled restored retrieval on a four-prompt subset (0/4 to 4/4).

Decode graph warmup and capture reuse the same `ForwardBatch`. Warmup populates `npu_indexer_sin_cos_cache`, so the old attribute check skips the position lookup during capture. Replay then reads the warmup sin/cos tensors even when the positions buffer changes. This also reproduces at small position offsets.

## Modifications

- Share the lookup between the native NeoX path and the unfused Q path in `_try_fused_prep_qwk`.
- Store the first participating indexer's layer ID with the tensors on `ForwardBatch`. For a fixed graph with layers visited in increasing order, reaching that layer again starts a new lookup. This records the gather in the graph and preserves reuse by subsequent layers, including when the first layer ID is nonzero.

## Accuracy Tests

**Isolated NPU graph replay on this diff** (base `22a4d92580d9`). I ran both original cache blocks and the new helper in isolation on Ascend. The table shows exact equality with a fresh lookup for four consecutive positions at each offset. Starting the two layers at IDs 0 and 7 gave identical results. Both tensors were shared across the two layers.

| Lookup | 0 (warmup) | 65,536 | 131,072 | 131,076 | 1 |
| --- | --- | --- | --- | --- | --- |
| Original native | pass | fail | fail | fail | fail |
| Original fused prep, unfused Q | pass | fail | fail | fail | fail |
| Shared helper | pass | pass | pass | pass | pass |

<details>
<summary>Reproduction steps without model weights</summary>

1. Create a random BF16 `cos_sin_cache` of shape `[163840, 64]` on NPU and a four-element int64 `positions` buffer initialized to `[0, 1, 2, 3]`.
2. In one forward, call the lookup for two consecutive layers sharing the same table and batch. Check that the second layer reuses both tensors by identity. Return `torch.cat((sin, cos), dim=-1)` so the graph has a consumer even if it skips the lookup.
3. Warm up twice on a side stream. Capture the same forward with `torch.npu.NPUGraph` and `auto_dispatch_capture=True` using the **same batch object**.
4. For each offset above, update `positions` in place with `copy_`, replay, and compare the output against a direct gather, chunk, repeat and reshape to `[4, 1, 1, 128]`. Repeat with layers 7 and 8.

</details>

**End-to-end on v1.0.0** (`168f85b3a1d8`, four Ascend A3 nodes, disaggregated prefill/decode, DeepSeek-V3.2 W8A8, NEXTN and NPU graphs enabled). These runs used the original first-layer refresh fix on the decode workers. This PR adapts it to both paths on main. I have not rerun the full deployment on main.

We matched request bodies including input token IDs and sampling parameters, used temperature 0, allowed EOS, and verified 131,072 input tokens per request. Retrieval allowed up to 32 output tokens and reasoning up to 512.

| Metric | Baseline | Refresh on first layer |
| --- | ---: | ---: |
| 128K five-digit retrieval, exact | 0/8 | 8/8 |
| 128K directory reasoning, exact | 0/8 | 6/8 |
| 128K responses starting with a loop | 15/16 | 0/16 |
| 64K retrieval control, exact | 4/4 | 4/4 |

A loop means a prefix of 1–8 characters repeated at least eight times consecutively. Two reasoning answers still selected the wrong record.

## Speed Tests and Profiling

On the same release setup, one fixed-length batch per variant (8 requests, concurrency 8, 131,072 input and 1,024 output tokens, seed 7) measured 61.79 vs 70.03 output tokens/s and 33.38 vs 21.82 ms mean TPOT (baseline vs patched). The patched run went first. The benchmark repeats prompt fragments to reach the target length, and all eight patched completions continued those patterns. With periodic inputs and one batch per variant, these numbers do not establish a speedup in useful work.

## Checklist

- [x] Ran pre-commit on both changed files.
- [x] Verified the lookup with NPU graph replay and checked the underlying fix in release E2E runs.
- [x] Included accuracy and throughput observations with their limitations.
- [x] Followed the repository's code style. No user-facing configuration or API changes require documentation.
