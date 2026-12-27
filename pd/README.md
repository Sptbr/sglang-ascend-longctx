# Four-node DeepSeek-V3.2 W8A8 P/D experiments on Ascend A3

These are independent patches for stock SGLang v1.0.0 at
`168f85b3a1d85935da845cef2dd7fdd777329db1`. Start from the clean tag.
Do not combine with the repository's single-node overlay. Each phase
runs on two 16-device hosts. Use the same profile on all four hosts.

* `fv` applies the D-side graph RoPE refresh and retains the original
  CP32 prefill and 3-step NEXTN decoder. This is the comparison baseline.
* `fr2` adds paired contiguous CP blocks, four independent KV senders,
  optional candidate reuse in 22 middle P layers, adaptive 3/7-step
  verification and FuseEP. Reusing selections is an approximation.
  Every layer still writes index keys and the target verifies proposals.
* `stage` adds `pipeline.patch` on top of fr2 prefill only. After the first
  layer, it launches the Lightning Indexer kernel on a side stream while
  the main stream computes the query transform, RoPE and the MLA KV gather.
  Both CP collectives stay on the main stream. The consumer joins before
  sparse attention. A valid reuse hit computes only the rotated key,
  gathers and writes it, then returns the preceding layer's candidate IDs.
  If the layer, location object or row count changes it falls back to
  scoring. D uses exactly the fr2 patches, including the RoPE refresh.

For stage, `PD_P_CHUNK=49152` is the default. The experimental value
65536 caps the P cache at 132608 tokens but still ran out of memory in
the prefill MoE down projection during a 128K batch. Avoid it for service.
`PD_P_MIDDLE_K` defaults to 2048. Lower settings (1024 or
1536) change candidate selection in P layers 8 through 51 and should only
be used for explicit accuracy experiments. Both P hosts must agree.

Optional stage experiment `PD_P_SPREAD=1` constructs a static EP32
placement using SGLang's native expert loader and dispatcher. Each P rank
gets one logical expert from each routing group. It is intended to reduce
the concentration of selected experts, without changing the logical
routes. It may increase communication fanout. Test it separately.

### Reproducing the compact experiment

For the baseline, export `PD_PROFILE=fv` on all four hosts. For a second
run in fresh directories, use the following settings on all four hosts
before invoking the workers and router. The experiment name **compact**
refers to this combination of stage options.

    export PD_PROFILE=stage
    export PD_P_CHUNK=49152
    export PD_P_MIDDLE_K=1024
    export PD_P_SPREAD=0

Only prefill uses the three `PD_P_*` options. Decode still uses the fr2
implementation with the graph RoPE fix. The lower candidate cap and
cross-layer reuse can change answers. Keep the baseline for rollback
and check natural completions, including truncation, before adopting
this setting. Fixed-length token throughput alone cannot establish
the rate of correct answers.

## Running

Copy this directory to a **fresh local directory outside a Git checkout**
on each host inside the A3 image. Set `SGLANG_ROOT` to the clean checkout,
`MODEL_PATH` to the mounted ModelSlim weights, `P_IPS` and `D_IPS` to two
space-separated addresses each, `NET_IFNAME` to the network interface,
and `PD_PROFILE` to the chosen profile. Export all variables. Launch
`bash worker.sh prefill 0`, `bash worker.sh prefill 1`,
`bash worker.sh decode 0` and `bash worker.sh decode 1` on the respective
hosts. Only use trusted weights and an isolated service network.
After health checks pass start `bash worker.sh router` on the benchmark
host. The router only listens on loopback. Use a new directory per run.

Set `DATASET_PATH` to the ShareGPT JSON file. Run `python3 fresh.py`,
`python3 qa.py 0 27`, `bash bench.sh`, `python3 probe.py 32 65536 131072`
and `python3 holdout.py 32 65536 131072` in order. Save each Python
program's stdout separately as JSONL. Keep raw records local as they
may contain text, deployment details and generated answers.

The fixed-length tests use one warmup per point. C is the in-flight
request cap and N is the total request count. C16/N32 and C8/N16
are finite runs. Match lengths, C, N and seed before taking throughput
ratios. Report request E2E and TTFT in seconds and TPOT in ms alongside
output tokens per wall second. Synthetic repeated prompts can make
speculative decoding easier. Score natural answers separately.

## Checks and paired comparisons

Use `python3 check.py /path/to/stock/sglang` for patch, syntax and guard
checks. `python3 check_keys.py /path/to/stock/sglang` needs CPU PyTorch
and checks key layout and reuse fallbacks. These checks do not simulate
NPU concurrency or network transfers.

For each profile keep a separate local directory with the executed
`bench.sh`, result JSONL files and a phase log. To reproduce the quality
timing in `run.log`, write a line `qa <unix seconds>`, then the elapsed
seconds printed by qa.py on stderr, then `performance <unix seconds>`.
Name the four quality files fresh.jsonl, answers.jsonl, prefix.jsonl
and holdout.jsonl in test order.

    python3 compare.py BASE_DIRECTORY TEST_DIRECTORY LOCAL_OUTPUT
    python3 quality.py BASE_DIRECTORY TEST_DIRECTORY LOCAL_OUTPUT

The performance script checks the exact length of every response,
verification status, matched request plans and the mean latency identity.
It pools token rates by wall time, averages per-request latencies and
reports the worst individual batch P95. The three input seeds are not
independent deployment restarts. The accuracy script pairs requests by
hash. Some checks overlap, in particular the 128K and 24-question sets.

In `pairs.csv`, `limit30_s` is the baseline batch duration divided by
1.30. Subtract the measured candidate duration to get `slack30_s`.
A negative value means that the batch missed the throughput target.
This measures sensitivity at a fixed baseline, not the probability of
passing a future run. For each side, `longest_*` reconstructs the
longest request using its own TTFT and the sum of its streaming
intervals. The longest request need not finish last when N exceeds C.
