# Four-node DeepSeek-V3.2 W8A8 P/D experiments on Ascend A3

These are independent patches for stock SGLang v1.0.0 at
`168f85b3a1d85935da845cef2dd7fdd777329db1`. Start from the clean tag.
Do not combine with the repository's single-node overlay. Each phase
runs on two 16-device hosts. Use the same profile on all four hosts.

### Reproduce the archived comparison

The [experiment archive](https://github.com/Sptbr/sglang-ascend-longctx/tree/archive/pd-experiments-20261228/data/PD_exact)
records the exact code revision, fixed-length workloads and natural-answer
results for the two configurations below. Start each arm in a fresh
directory on each host. Use the same model, seeds and request plan.

| Arm | PD_PROFILE | PD_P_REUSE | PD_P_MIDDLE_K | PD_P_DP | PD_D_WIDE |
| --- | --- | ---: | ---: | ---: | ---: |
| Corrected baseline (`fv`) | fv | 0 | 2048 | 1 | 0 |
| Long verification window (`wideb`) | direct | 0 | 2048 | 1 | 1 |

For `wideb`, keep `PD_P_CHUNK=49152` and `PD_P_SPREAD=0`. Both arms
use the same decode RoPE fix. The comparison changes several parts of
the serving stack. To compare decode policies with prefill held fixed,
compare `wideb` with `exact`, the same direct profile with `PD_D_WIDE=0`.
See [Running](#running) for the environment and launch order.

### Profiles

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

### Direct paged writes and per-layer selection

Use `PD_PROFILE=direct` to apply `direct.patch` after both prefill
patches. Keep `PD_P_CHUNK=49152` and `PD_P_SPREAD=0`. An eligible
paired chunk contains 64 equal pieces on 32 CP ranks. Rank r gathers
pieces r and 63-r. Compute the corresponding permutation of the cache
slots once per chunk and scatter rank-ordered index keys and MLA KV
to those slots. This avoids restoring full token order in two large
tensors per layer. Project the query while the indexer scores, write
the cache before the stream join and skip the second cache write in
sparse attention. The ordinary CP path handles unsupported layouts.

Use identical direct workers for all four arms. Set these options on
both prefill hosts before launching each arm.

| Arm | PD_P_REUSE | PD_P_MIDDLE_K |
|---|---|---|
| exact | 0 | 2048 |
| reuse | 1 | 2048 |
| half | 0 | 1024 |
| both | 1 | 1024 |

Only the first arm computes every layer's full selection. Its label
describes the algorithm, without promising bitwise repeatability.
The last arm uses the two approximations of compact on the same
direct-write implementation as the controls. Run `check_direct.py`
with the same clean source argument as `check.py` to compare cache
contents on the CPU, including discontiguous pages.

### Experimental prefill attention groups

Start from the exact arm and set `PD_P_DP=2` on all four hosts for
the two-group trial. The default of 1 leaves the patches disabled.
With 2, the prefill TP32 instance uses two attention groups of CP16,
one request slot per group and the TP-sharded output head. With an aggregate chunk
budget of 49152, the parallel hook assigns 24576 tokens per group.
Expert dispatch still spans both hosts. Each group registers local CP
ranks 0, 4, 8 and 12 for the four receivers. The handoff checks both
DP and CP sizes. The cache permutation uses 2 × CP pieces per group.
The optional four-group geometry (CP8) is for offline testing.

The first two-group launch with a DP LM head and static fraction 0.84
reported 58624 cache slots, so the server rejected long inputs.
The two-group trial uses static fraction 0.94 with a hard cap of 132608
slots and removes the DP LM head on P. Check the P log for the allocated
slot count and available memory before serving. Both settings depend
on the exact model and device. The default single-group path is unchanged.

`check.py` exercises sender registration and receiver mapping with
a mock transport. Test real handoffs and uneven prompt lengths on
the cluster before any deployment. These flags are experimental.

### Experimental longer verification on D

Set `PD_D_WIDE=1` with `PD_PROFILE=direct` on both decode hosts to
apply `wide.patch`. Keep the exact prefill configuration for an isolated
comparison. The default 3/7 step controller is unchanged without this flag.
The experiment switches between 3 and 15 speculative steps, verifies at
most 16 tokens per sequence, and reserves dispatch for 4 × 16 tokens per
rank. The draft model still takes two extra forward passes. The long tier
uses repeated placeholders for the remaining proposals if suffix lookup
misses. Skip 12 position increments in one operation to keep graph replay
aligned. Each sequence looks up its own history and validates its own
bonus token before replacing proposals. Only target verification can
commit them. Greedy, top-k 1 only. No extra index pruning is enabled.

With 64 dispatch slots on A3 the FuseEP tiling diagnostic requested at
least 449 MB of HCCL buffers. This experiment raises the decode buffer
from 400 to 512 MB. The smaller window retains its prior setting.

This is a hypothesis about repetitive workloads. Unpredictable text may
make the larger window slower. Check quality separately, including on
natural answers. Run `python3 check_wide.py /path/to/stock/sglang` with
CPU PyTorch to test the patch combinations, stale-anchor fallback,
per-request isolation and switching thresholds.

### Paired quality study

Keep all data and output directories outside this checkout. Use the
matching model tokenizer, [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2)
data.json and [GSM8K](https://github.com/openai/grade-school-math)
test.jsonl. Name the files tokenizer.json, longbench-v2.json and
gsm8k.jsonl under INPUT. The builder checks their SHA-256 values.

    python3 scale_cases.py INPUT STUDY/packed
    python3 scale_run.py STUDY/packed STUDY/fv/scale.jsonl
    python3 scale_run.py STUDY/packed STUDY/fv/repeat.jsonl --limit 128
    python3 scale_run.py STUDY/packed STUDY/exact/scale.jsonl
    python3 scale_stats.py STUDY LOCAL_SUMMARY --groups fv repeat exact

Run each command against the corresponding deployment. Save the
driver's stdout in that arm's run.log, appending an EXIT 0 line only
after success. For the other arms change the output directory. After
all runs, omit `--groups` to include all paired comparisons. The
runner uses four clients and greedy streaming requests. TTFT starts
at request submission. TPOT excludes single-token responses.

The multiple-choice subset keeps whole documents that fit between
8K and 128K input tokens and adds up to 63 newline tokens for CP.
For these items the runner moves five instruction tokens to a fixed
answer cue ending in an open parenthesis. Score only an unambiguous
initial letter followed by a closing parenthesis or the end. A valid
letter still counts when later explanation reaches the 8-token cap.
For the two integer tasks allow up to 512 tokens. At that limit
require a boxed integer and never parse an unfinished calculation.
The arithmetic variant embeds a held-out math question in unrelated
numbered questions. Synthetic linked records test retrieval and
calculation. Report these tasks separately. These prompts and scores
are specific to this experiment and cannot be substituted for an
official leaderboard result. Count missing answers as errors.

Pair by input digest and item ID. The comparison reports both
directions of correctness change, exact two-sided McNemar tests and
95% paired, task-stratified bootstrap intervals. Apply Holm correction
across the three primary contrasts of exact against reuse, half and
both. The repeat arm measures the same deployment on a subset.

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

`pooled.csv` separates a single wave (N=C) from batches that refill
client slots (N>C). The experiment uses N=2C for the latter. Neither is
a steady-state load test. Rates use summed output tokens and duration.
Latencies are request-weighted. Always report the mix and the individual
batches alongside the pooled result. Long repeated suffixes in generated
text can strongly favor speculative verification.

To compare a completed longer-window QA arm in `wideb/`, append
`--groups fv exact reuse half both repeat wideb` to the scale_stats.py
command. The three primary approximation comparisons stay unchanged.

In `pairs.csv`, `limit30_s` is the baseline batch duration divided by
1.30. Subtract the measured candidate duration to get `slack30_s`.
A negative value means that the batch missed the throughput target.
This measures sensitivity at a fixed baseline, not the probability of
passing a future run. For each side, `longest_*` reconstructs the
longest request using its own TTFT and the sum of its streaming
intervals. The longest request need not finish last when N exceeds C.
