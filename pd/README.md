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
