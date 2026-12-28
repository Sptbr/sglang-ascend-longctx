"""Fail closed on mismatched loads, incomplete results or extra records."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = ("rate", "e2e_s", "ttft_s", "tpot_ms")
SHAPE = ("input_k", "out", "c", "n")
KEY = (*SHAPE, "seed")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def write(folder, filename, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def slowest(x, name):
    """Decompose the longest request, keeping both phases on the same row."""
    count = x["completed"]
    ttfts, intervals = x["ttfts"], x["itls"]
    require(len(ttfts) == len(intervals) == count and count > 0,
            f"Missing request timing details in {name}")
    rows = []
    for first, gaps in zip(ttfts, intervals):
        # Speculative responses can stream several tokens per event.
        require(math.isfinite(first) and first > 0 and gaps
                and all(math.isfinite(t) and t >= 0 for t in gaps),
                f"Invalid request timing details in {name}")
        rest = math.fsum(gaps)
        rows.append((first + rest, first, rest))
    for i, metric in enumerate(("mean_e2e_latency_ms", "mean_ttft_ms")):
        # A short interval after the final streaming event may be included
        # in the client measurement but absent in the reconstructed E2E.
        mean = math.fsum(t[i] for t in rows) / count
        require(abs(mean - x[metric] / 1000) < .01, f"Inconsistent {metric} in {name}")
    longest, first, rest = max(rows)
    return dict(longest_e2e_s=longest, longest_ttft_s=first, longest_after_first_s=rest)


def read(folder):
    script = (folder / "bench.sh").read_text(encoding="utf-8")
    spec = [tuple(map(int, line.split()[1:])) for line in script.splitlines()
            if line.startswith("probe ")]
    require(spec and "--random-range-ratio 1" in script and "--warmup-requests 1" in script,
            f"Unknown test plan in {folder}")
    # SGLang appends records. Older runs used one basename for two 128K
    # shapes with different N. Consume in launch order and check every N.
    files = {p: p.read_bytes().splitlines() for p in folder.glob("c*_n*_o*_x*.jsonl")}
    rows = {}
    for length, cap, count, seed, out, run in spec:
        name = folder / f"c{cap}_n{length}_o{out}_x{run}.jsonl"
        require(files.get(name), f"Missing or reused result {name}")
        x = json.loads(files[name].pop(0))
        if not files[name]:
            del files[name]
        key = (length // 1024, out, cap, count, seed)
        require(length % 1024 == 0 and key not in rows, f"Duplicate or invalid shape {key}")
        require(x["completed"] == count and x["max_concurrency"] == cap
                and x["input_lens"] == [length] * count and x["output_lens"] == [out] * count
                and x["total_input_tokens"] == count * length
                and x["total_output_tokens"] == count * out
                and len(x["generated_texts"]) == count and not any(x["errors"]),
                f"Failed or truncated requests in {name}")
        row = dict(zip(KEY, key))
        row.update(seconds=x["duration"], rate=count*out/x["duration"],
                   e2e_s=x["mean_e2e_latency_ms"]/1000, ttft_s=x["mean_ttft_ms"]/1000,
                   tpot_ms=x["mean_tpot_ms"], p95_e2e_s=x["p95_e2e_latency_ms"]/1000,
                   p95_ttft_s=x["p95_ttft_ms"]/1000, p95_tpot_ms=x["p95_tpot_ms"])
        require(all(math.isfinite(v) and v > 0 for k, v in row.items() if k != "seed")
                and math.isclose(row["rate"], x["output_throughput"], rel_tol=1e-6),
                f"Invalid timings in {name}")
        # Equal output lengths are essential for this check on means.
        residual = row["e2e_s"] - row["ttft_s"] - (out-1)*row["tpot_ms"]/1000
        require(abs(residual) < .01, f"Inconsistent latency decomposition in {name}")
        row.update(slowest(x, name))
        rows[key] = row
    require(not files, f"Unmatched files or records in {folder}")
    return rows


def compare(ref, candidate):
    require(list(ref) == list(candidate), "Workloads, seeds or execution order differ")
    by_shape = defaultdict(list)
    pairs = []
    for key, a in ref.items():
        b = candidate[key]
        pair = dict(zip(KEY, key))
        for label, row in (("base", a), ("opt", b)):
            pair.update({label+"_"+k: row[k] for k in row if k not in KEY})
        pair["gain_pct"] = 100*(b["rate"]/a["rate"]-1)
        pair["pass30"] = int(pair["gain_pct"] >= 30 and b["tpot_ms"] <= 30)
        # Holding the paired baseline and token count fixed, how many
        # seconds can this batch lose before it misses the throughput goal?
        pair["limit30_s"] = a["seconds"] / 1.30
        pair["slack30_s"] = pair["limit30_s"] - b["seconds"]
        pair["slack30_pct"] = 100 * pair["slack30_s"] / b["seconds"]
        pairs.append(pair)
        by_shape[key[:-1]].append(pair)
    groups = []
    for shape, tests in by_shape.items():
        grp = dict(zip(SHAPE, shape))
        grp.update(rounds=len(tests), passes=sum(t["pass30"] for t in tests),
                   min_pct=min(t["gain_pct"] for t in tests),
                   max_pct=max(t["gain_pct"] for t in tests))
        for label in ("base", "opt"):
            seconds = sum(t[label+"_seconds"] for t in tests)
            total = grp["n"] * len(tests)
            grp[label+"_rate"] = total*grp["out"]/seconds
            for k in FIELDS[1:]:
                grp[label+"_"+k] = sum(t[label+"_"+k]*t["n"] for t in tests)/total
            # Do not average percentiles or call them a pooled percentile.
            for k in ("e2e_s", "ttft_s", "tpot_ms"):
                grp[label+"_worst_p95_"+k] = max(t[label+"_p95_"+k] for t in tests)
        grp["gain_pct"] = 100*(grp["opt_rate"]/grp["base_rate"]-1)
        groups.append(grp)
    return pairs, groups


def pool(pairs):
    """Pool only measured batches. Throughput uses time, latencies use requests."""
    require(pairs and all(0 < p["c"] <= p["n"] for p in pairs), "Bad concurrency")
    result = []
    for name, batch in (
        ("all", pairs),
        ("single", [p for p in pairs if p["n"] == p["c"]]),
        ("refill", [p for p in pairs if p["n"] > p["c"]]),
    ):
        if not batch:
            continue
        n = sum(p["n"] for p in batch)
        output = sum(p["n"] * p["out"] for p in batch)
        row = dict(load=name, rounds=len(batch), passes=sum(p["pass30"] for p in batch),
                   requests=n, output_tokens=output)
        for side in ("base_", "opt_"):
            total = math.fsum(p[side+"seconds"] for p in batch)
            row[side+"rate"] = output / total
            for field in ("e2e_s", "ttft_s", "tpot_ms"):
                key = side+field
                row[key] = math.fsum(p["n"] * p[key] for p in batch) / n
        row["gain_pct"] = 100 * (row["opt_rate"] / row["base_rate"] - 1)
        result.append(row)
    return result


def main(base, opt, output):
    pairs, groups = compare(read(base), read(opt))
    write(output, "pairs.csv", pairs)
    write(output, "summary.csv", groups)
    write(output, "pooled.csv", pool(pairs))
    print("K out C N | passes | pooled% min% | base -> opt rate, E2E s, TTFT s, TPOT ms")
    for g in groups:
        print(*(g[k] for k in SHAPE), f"| {g['passes']}/{g['rounds']} |",
              f"{g['gain_pct']:.2f} {g['min_pct']:.2f} |",
              *(f"{g['base_'+k]:.2f}->{g['opt_'+k]:.2f}" for k in FIELDS))


if __name__ == "__main__":
    main(*(Path(name) for name in sys.argv[1:]))
