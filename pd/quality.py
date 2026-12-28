"""Compare natural-end answers and retrieval outputs on identical request hashes."""
import json
import re
import sys
from pathlib import Path

from compare import require, write

TASKS = {"answers": 27, "fresh": 12, "prefix": 8, "holdout": 8}


def read(folder):
    answers = {}
    for task, expected in TASKS.items():
        data = [json.loads(line) for line in (folder / (task+".jsonl")).read_bytes().splitlines()]
        require(len(data) == expected, f"Missing {task} requests")
        for row in data:
            key = (task, row["digest"])
            require(key not in answers, f"Duplicate {key}")
            text = row["answer"].strip()
            correct = row["correct"] if task == "answers" else text == str(row["gold"])
            loop = re.match(r"^(.{1,8}?)\1{7,}", text, re.S)
            answers[key] = dict(input_tokens=row["n"], item=row.get("id", row.get("j")),
                                gold=str(row["gold"]), correct=int(correct), loop=int(bool(loop)),
                                tokens=row["tokens"])
    log = (folder / "run.log").read_text(encoding="utf-8")
    seconds = float(re.search(r"qa \d+\s+([\d.]+)\s+performance", log)[1])
    require(seconds > 0, "Invalid QA runtime")
    return answers, seconds


def main(base, opt, output):
    a, t0 = read(base)
    b, t1 = read(opt)
    require(a.keys() == b.keys(), "Requests were not identical")
    changes = []
    for key in a:
        before, after = a[key], b[key]
        require(all(before[k] == after[k] for k in ("gold", "input_tokens", "item")), key)
        changes.append(dict(task=key[0], digest=key[1], item=before["item"],
                            length=before["input_tokens"], base=before["correct"],
                            opt=after["correct"], loop_base=before["loop"], loop_opt=after["loop"],
                            base_tokens=before["tokens"], opt_tokens=after["tokens"]))
    write(output, "answers.csv", changes)
    summary = []
    for name, size, select in (
        ("qa24", 24, lambda r: r["task"] == "answers" and r["length"] % 1024 == 0),
        ("qa27", 27, lambda r: r["task"] == "answers"),
        ("128k20", 20, lambda r: r["length"] == 131072),
        ("128k16", 16, lambda r: r["length"] == 131072 and r["task"] != "holdout"),
        ("lookup", 28, lambda r: r["task"] != "answers"),
    ):
        rows = list(filter(select, changes))
        require(len(rows) == size, name)
        counts = {k: sum(r[k] for r in rows) for k in ("base", "opt", "loop_base", "loop_opt")}
        lost = sum(r["base"] > r["opt"] for r in rows)
        won = sum(r["base"] < r["opt"] for r in rows)
        summary.append(dict(group=name, n=size, **counts, lost=lost, won=won,
                            base_s=t0 if name == "qa27" else "", opt_s=t1 if name == "qa27" else "",
                            base_per_min=60*counts["base"]/t0 if name == "qa27" else "",
                            opt_per_min=60*counts["opt"]/t1 if name == "qa27" else ""))
        print(name, size, counts, "lost", lost, "won", won)
    write(output, "quality.csv", summary)


if __name__ == "__main__":
    main(*(Path(name) for name in sys.argv[1:]))
