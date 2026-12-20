#!/usr/bin/env python3
"""Helper for 4-node PD disaggregation smoke, long-context accuracy, and benchmark comparison.

Uses only Python standard library (+ optional transformers tokenizer if MODEL_PATH is present).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request


def http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> tuple[int, str]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def generate_once(router_url: str, prompt: str, max_new_tokens: int = 128, timeout: float = 600.0) -> dict:
    t0 = time.perf_counter()
    status, body = http_json(
        f"{router_url.rstrip('/')}/generate",
        {
            "text": prompt,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
            },
        },
        timeout=timeout,
    )
    elapsed = time.perf_counter() - t0
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {body[:300]}")
    obj = json.loads(body)
    text = obj.get("text", "")
    meta = obj.get("meta_info", {})
    return {
        "text": text,
        "elapsed_s": elapsed,
        "prompt_tokens": meta.get("prompt_tokens", 0),
        "completion_tokens": meta.get("completion_tokens", 0),
        "e2e_latency": meta.get("e2e_latency", elapsed),
    }


def cmd_health(args):
    targets = []
    if args.p0_url:
        targets.append(("Prefill-0", args.p0_url))
    if args.d0_url:
        targets.append(("Decode-0", args.d0_url))
    targets.append(("Router", args.router_url))

    all_ok = True
    for name, base in targets:
        base = base.rstrip("/")
        ok = False
        detail = ""
        for path in ("/health", "/v1/models", "/health_generate"):
            try:
                code, body = http_json(f"{base}{path}", timeout=15.0)
                if code == 200:
                    ok = True
                    detail = f"{path} -> HTTP 200"
                    break
                detail = f"{path} -> HTTP {code}"
            except Exception as e:
                detail = f"{path} -> {e}"
        mark = "PASS" if ok else "FAIL"
        print(f"[HEALTH][{mark}] {name:<10} ({base}) : {detail}")
        all_ok = all_ok and ok
    sys.exit(0 if all_ok else 1)


def cmd_smoke(args):
    tests = [
        (
            "arith",
            "Compute 37 * 24 step by step and give the final integer.\nAnswer: 37 * 24 = ",
            "888",
            64,
        ),
        (
            "capital",
            "Question: What is the capital city of France? Reply with one word.\nAnswer: ",
            "paris",
            32,
        ),
        (
            "zh_fact",
            "问题：中国的首都是哪座城市？请直接回答城市名称。\n回答：",
            "北京",
            32,
        ),
    ]
    passed = 0
    print(f"=== [SMOKE] Serial functional checks against {args.router_url} ===")
    for name, prompt, expected, max_tok in tests:
        res = generate_once(args.router_url, prompt, max_new_tokens=max_tok, timeout=180.0)
        ok = expected.lower() in res["text"].lower()
        passed += int(ok)
        snippet = res["text"].replace("\n", " ")[:100]
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:<8} elapsed={res['elapsed_s']:.2f}s "
            f"out_tok={res['completion_tokens']} text={snippet!r}"
        )

    conc = args.concurrency
    print(f"=== [SMOKE] Concurrent PD KV-transfer check (c={conc}) ===")
    prompts = [
        (
            i,
            f"Request #{i}: Compute {100 + i} + {200 + i}. Final integer only.\nAnswer: {100 + i} + {200 + i} = ",
            str(300 + 2 * i),
        )
        for i in range(conc)
    ]
    t0 = time.perf_counter()
    conc_ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {
            ex.submit(generate_once, args.router_url, p, 32, 180.0): (i, exp)
            for i, p, exp in prompts
        }
        for fut in concurrent.futures.as_completed(futs):
            i, exp = futs[fut]
            res = fut.result()
            ok = exp in res["text"]
            conc_ok += int(ok)
            if not ok:
                print(f"  [FAIL] conc req #{i}: expected {exp!r}, got {res['text'][:80]!r}")
    dt = time.perf_counter() - t0
    print(f"  [{'PASS' if conc_ok == conc else 'FAIL'}] concurrent c={conc}: {conc_ok}/{conc} passed in {dt:.2f}s")
    ok_all = (passed == len(tests)) and (conc_ok == conc)
    sys.exit(0 if ok_all else 1)


def _load_tokenizer(model_path: str | None):
    if not model_path or not os.path.isdir(model_path):
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        return None


def _build_haystack_prompt(
    target_tokens: int,
    needles: list[tuple[float, str]],
    question: str,
    seed: int,
    tokenizer=None,
) -> str:
    """Build a non-repeating long prompt of ~target_tokens with needles at specified depth ratios."""
    sample_line = (
        "Record #000123 | Cluster node-04 telemetry audit: link utilization 62.4%, "
        "thermal margin nominal at 47.8C, packet crc ok, queue depth 14, checksum a9f31c8e.\n"
    )
    if tokenizer is not None:
        toks_per_line = max(1, len(tokenizer.encode(sample_line, add_special_tokens=False)))
    else:
        toks_per_line = 34

    overhead_toks = 120
    num_lines = max(20, (target_tokens - overhead_toks) // toks_per_line)

    # Sort needles by target line index
    insert_map: dict[int, list[str]] = {}
    for ratio, text in needles:
        idx = max(1, min(num_lines - 1, int(num_lines * ratio)))
        insert_map.setdefault(idx, []).append(text)

    parts = [
        "Below is a long system audit log containing embedded vault passkeys. "
        "Read carefully and answer the final question accurately.\n\n"
    ]
    for i in range(num_lines):
        if i in insert_map:
            for ntext in insert_map[i]:
                parts.append(f"\n>>> IMPORTANT NOTICE: {ntext} <<<\n\n")
        # Unique deterministic filler per line (no prefix cache overlap across seeds)
        h = (i * 2654435761 + seed * 40503) & 0xFFFFFFFF
        parts.append(
            f"Record #{seed:02d}-{i:06d} | Node-{(h % 64):02d} telemetry audit: "
            f"link util {((h >> 8) % 900) / 10.0:4.1f}%, temp {35 + ((h >> 16) % 350) / 10.0:4.1f}C, "
            f"queue {(h >> 4) % 64:02d}, tag {h:08x}.\n"
        )
    parts.append("\n--- END OF LOG ---\n")
    parts.append(question)
    return "".join(parts)


def cmd_accuracy(args):
    tokenizer = _load_tokenizer(args.model_path)
    tok_src = "AutoTokenizer" if tokenizer is not None else "heuristic (~34 tok/line)"
    print(f"=== [ACCURACY] Long-context Needle-in-a-Haystack PD verification ({tok_src}) ===")

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    results = []
    total = 0
    passed = 0

    for li, ctx_len in enumerate(lengths):
        # 3 single-needle depths (front / middle / tail) + 1 dual-needle arithmetic check
        cases = [
            (
                f"{ctx_len // 1024}k_front",
                [(0.12, f"The secret passkey for vault Alpha-{li} is 739184.")],
                f"Question: Based on the log above, what is the exact 6-digit secret passkey for vault Alpha-{li}?\n"
                f"Answer: The 6-digit passkey for vault Alpha-{li} is ",
                "739184",
            ),
            (
                f"{ctx_len // 1024}k_mid",
                [(0.50, f"The secret passkey for vault Beta-{li} is 482915.")],
                f"Question: Based on the log above, what is the exact 6-digit secret passkey for vault Beta-{li}?\n"
                f"Answer: The 6-digit passkey for vault Beta-{li} is ",
                "482915",
            ),
            (
                f"{ctx_len // 1024}k_tail",
                [(0.88, f"The secret passkey for vault Gamma-{li} is 916204.")],
                f"Question: Based on the log above, what is the exact 6-digit secret passkey for vault Gamma-{li}?\n"
                f"Answer: The 6-digit passkey for vault Gamma-{li} is ",
                "916204",
            ),
            (
                f"{ctx_len // 1024}k_dual_sum",
                [
                    (0.25, f"The integer code for SensorX-{li} is 314."),
                    (0.75, f"The integer code for SensorY-{li} is 528."),
                ],
                f"Question: Find the integer codes for SensorX-{li} and SensorY-{li} in the log above, and output their exact sum.\n"
                f"Answer: SensorX-{li} + SensorY-{li} = ",
                "842",
            ),
        ]

        for ci, (cname, needles, q, expected) in enumerate(cases):
            total += 1
            prompt = _build_haystack_prompt(ctx_len, needles, q, seed=100 * li + ci + 1, tokenizer=tokenizer)
            res = generate_once(args.router_url, prompt, max_new_tokens=96, timeout=900.0)
            ok = expected in res["text"]
            passed += int(ok)
            snippet = res["text"].replace("\n", " ")[:90]
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {cname:<16} prompt_tok={res['prompt_tokens']:>6} "
                f"e2e={res['elapsed_s']:>6.2f}s expect={expected} got={snippet!r}"
            )
            results.append(
                {
                    "case": cname,
                    "target_tokens": ctx_len,
                    "prompt_tokens": res["prompt_tokens"],
                    "elapsed_s": round(res["elapsed_s"], 3),
                    "expected": expected,
                    "passed": ok,
                    "output_snippet": snippet,
                }
            )

    print(f"=== [ACCURACY] Summary: {passed}/{total} PASSED ({100.0 * passed / max(1, total):.1f}%) ===")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"passed": passed, "total": total, "results": results}, f, indent=2)
    sys.exit(0 if passed == total else 1)


def _pct(arr: list[float], q: float) -> float:
    if not arr:
        return 0.0
    s = sorted(arr)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (k - lo) * (s[hi] - s[lo])


def _parse_bench_jsonl(fp: str) -> dict:
    with open(fp, encoding="utf-8") as f:
        line = f.readline().strip()
    d = json.loads(line)
    itls_all = [x * 1000.0 for seq in d.get("itls", []) for x in seq]
    max_itl = max(itls_all) if itls_all else d.get("max_itl_ms", 0.0)
    ttfts = d.get("ttfts", [])
    e2els = [ttfts[i] + sum(d["itls"][i]) for i in range(len(ttfts))] if ttfts and d.get("itls") else []
    mean_e2el = (sum(e2els) / len(e2els)) if e2els else d.get("mean_e2e_latency_ms", 0.0) / 1000.0
    p99_ttft = _pct(ttfts, 99) if ttfts else d.get("p99_ttft_ms", 0.0) / 1000.0
    return {
        "file": os.path.basename(fp),
        "completed": d.get("completed", 0),
        "concurrency": d.get("max_concurrency", 0),
        "out_tps": d.get("output_throughput", 0.0),
        "mean_ttft_s": d.get("mean_ttft_ms", 0.0) / 1000.0,
        "p99_ttft_s": p99_ttft,
        "mean_tpot_ms": d.get("mean_tpot_ms", 0.0),
        "p99_tpot_ms": d.get("p99_tpot_ms", 0.0),
        "max_itl_ms": max_itl,
        "mean_e2el_s": mean_e2el,
        "accept_len": d.get("accept_length", 0.0) or 0.0,
    }


def cmd_compare(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, "*.jsonl")))
    if not files:
        print(f"No .jsonl benchmark files found in {args.out_dir}")
        sys.exit(1)

    rows = []
    # Expected naming: <tag>__<case>.jsonl
    baseline_tps: dict[str, float] = {}
    for fp in files:
        try:
            r = _parse_bench_jsonl(fp)
        except Exception as e:
            print(f"[WARN] Failed to parse {fp}: {e}")
            continue
        stem = os.path.basename(fp).replace(".jsonl", "")
        if "__" in stem:
            tag, case = stem.split("__", 1)
        else:
            tag, case = stem, "default"
        r["tag"] = tag
        r["case"] = case
        rows.append(r)
        if tag == "baseline":
            baseline_tps[case] = r["out_tps"]

    rows.sort(key=lambda r: (r["case"], 0 if r["tag"] == "baseline" else 1, r["tag"]))
    hdr = (
        f"{'Case':<16} {'Tag':<16} {'n':>3} {'c':>3} {'OutTPS':>8} {'vsBase':>8} "
        f"{'TTFT':>7} {'P99TTFT':>8} {'TPOT':>7} {'P99TPOT':>8} {'MaxITL':>8} {'AccLen':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        base = baseline_tps.get(r["case"], 0.0)
        if base > 0 and r["tag"] != "baseline":
            delta = f"{(r['out_tps'] / base - 1.0) * 100.0:+7.1f}%"
        elif r["tag"] == "baseline":
            delta = "  base  "
        else:
            delta = "   --   "
        print(
            f"{r['case']:<16} {r['tag']:<16} {r['completed']:>3} {r['concurrency']:>3} "
            f"{r['out_tps']:>8.2f} {delta:>8} "
            f"{r['mean_ttft_s']:>6.2f}s {r['p99_ttft_s']:>7.2f}s "
            f"{r['mean_tpot_ms']:>6.2f}ms {r['p99_tpot_ms']:>7.2f}ms "
            f"{r['max_itl_ms']:>7.1f}ms {r['accept_len']:>6.2f}"
        )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("health")
    p_h.add_argument("--router-url", required=True)
    p_h.add_argument("--p0-url", default="")
    p_h.add_argument("--d0-url", default="")
    p_h.set_defaults(func=cmd_health)

    p_s = sub.add_parser("smoke")
    p_s.add_argument("--router-url", required=True)
    p_s.add_argument("--concurrency", type=int, default=4)
    p_s.set_defaults(func=cmd_smoke)

    p_a = sub.add_parser("accuracy")
    p_a.add_argument("--router-url", required=True)
    p_a.add_argument("--model-path", default="")
    p_a.add_argument("--lengths", default="49152,131072")
    p_a.add_argument("--out-json", default="")
    p_a.set_defaults(func=cmd_accuracy)

    p_c = sub.add_parser("compare")
    p_c.add_argument("--out-dir", required=True)
    p_c.set_defaults(func=cmd_compare)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
