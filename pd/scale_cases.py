"""Build paired requests offline. Keep the resulting prompts and answers local."""
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import random
import re

SEED = 912281
MAX_N = 131072
K = 1024
TASK_LENGTHS = (16, 16, 16, 32, 48, 48, 64, 128)
START = [0, 128803]
END = [128804, 128799]
ASK = "\nShow the calculation briefly. End with only the signed integer answer in \\boxed{}."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(text):
    return tok.encode(text, add_special_tokens=False).ids


def lb(row):
    # A lower bound in bytes avoids spending minutes on multi-megabyte documents.
    # Exclude only where even the longest token cannot fit the whole document.
    if len(row["context"].encode()) > max_bytes * MAX_N:
        return None
    options = "\n".join(letter+". "+row["choice_"+letter] for letter in "ABCD")
    first = START + encode("Read the following material and answer the question.\n\n")
    last = encode("\n\nQuestion: "+row["question"]+"\n"+options+
                  "\nReturn only the letter of the best answer (A, B, C or D).")+END+encode("\n\n")
    # Encode the document by paragraphs at explicit newline boundaries, stopping
    # only if the full prompt cannot fit. Never grade a truncated document.
    context = row["context"]
    pieces = []
    pos = 0
    while pos < len(context):
        stop = context.find("\n", pos+24000, pos+48000)
        stop = stop+1 if stop >= 0 else min(pos+48000, len(context))
        pieces.extend(encode(context[pos:stop]))
        pos = stop
        if len(first)+len(pieces)+len(last) > MAX_N:
            return None
    n = len(first)+len(pieces)+len(last)
    if n < 8192:
        return None
    # Up to 63 newline tokens at a document boundary for paired CP.
    ids = first + pieces + encode("\n")*((-n) % 64) + last
    assert len(ids) % 64 == 0 and row["answer"] in "ABCD"
    return dict(uid="lb-"+row["_id"], task="lb", kind=row["domain"], raw_n=n,
                ids=ids, gold=row["answer"], cap=32)


def stretch(front, tail, n, pool, rng, inserts):
    """Mix intact records at randomized depths, with no answer in the instructions."""
    budget = n-len(front)-len(tail)-sum(map(len, inserts))
    start = rng.randrange(0, len(pool)//2)
    rows, total = [], 0
    while total + len(pool[start]) <= budget:
        rows.append(pool[start])
        total += len(pool[start])
        start += 1
    assert len(rows) >= 8
    slots = sorted(rng.sample(range(1, len(rows)), len(inserts)))
    for i, value in reversed(list(zip(slots, inserts))):
        rows.insert(i, value)
    ids = front[:]
    for row in rows:
        ids.extend(row)
    ids += encode("\n")*(budget-total)+tail
    assert len(ids)==n
    return ids


def gsm_cases(dataset):
    data = [json.loads(line) for line in dataset.read_bytes().splitlines()]
    assert len(data) == 1319
    order = list(range(len(data)))
    random.Random(SEED).shuffle(order)
    # Held-out distractors contain only questions, never solutions.
    keep = 384
    filler = [encode(f"Problem {100000+i}: "+data[i]["question"]+"\n\n") for i in order[keep:]]
    assert sum(map(len, filler)) >= 50000
    for i, j in enumerate(order[:keep]):
        rng = random.Random(SEED+i)
        n = TASK_LENGTHS[i%len(TASK_LENGTHS)]*K
        key = rng.randrange(200000, 999999)
        gold = data[j]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        assert re.fullmatch(r"-?\d+", gold), gold
        first = START+encode("The following collection contains independent math problems. Each has its own problem number.\n")
        last = encode(f"\nSolve only problem {key}."+ASK)+END+encode("\n\n")
        focus = encode(f"Problem {key}: "+data[j]["question"]+"\n\n")
        pool = filler[:]
        rng.shuffle(pool)
        # Assign new numbers if more distractors are needed than the test split provides.
        if sum(map(len, pool)) < 2*n+512:
            for repeat in range(1, 5):
                extra = order[keep:]
                rng.shuffle(extra)
                pool += [encode(f"Problem {100000+repeat*2000+r}: "+data[r]["question"]+"\n\n")
                         for r in extra]
                if sum(map(len, pool)) >= 2*n+512:
                    break
        yield dict(uid="gsm-"+str(j), task="gsm", kind="math", gold=gold, cap=512,
                   ids=stretch(first, last, n, pool, rng, [focus]))


def records():
    def row(a, b, count, pin):
        return encode(f"R{a} -> R{b} | count {count} | PIN {pin}\n")
    rng0 = random.Random(SEED+9000)
    fillers = [row(100000+i, rng0.randrange(200000, 299999),
                   rng0.randrange(10, 100), rng0.randrange(10000, 100000))
               for i in range(16000)]
    for i in range(384):
        rng = random.Random(SEED+10000+i)
        a,b,c,d = rng.sample(range(10000, 100000), 4)
        x,y,z,w = [rng.randrange(10, 100) for _ in range(4)]
        p,q,r,s = rng.sample(range(10000, 100000), 4)
        targets = [row(a,b,x,p), row(b,c,y,q), row(c,d,z,r), row(d,a,w,s)]
        rng.shuffle(targets)
        n = TASK_LENGTHS[(i//4)%len(TASK_LENGTHS)]*K
        u,v = rng.sample(range(2, 15), 2)
        kind, ask, gold = [
            ("link", f"Give the PIN of the record linked from R{a}.", q),
            ("balance", f"Add counts at R{a} and R{c}, then subtract the count at R{b}.",x+z-y),
            ("chain", f"Follow exactly three links from R{a}. Give the PIN of the final record.",s),
            ("boxes", f"Each count is a number of boxes. Each box at R{a} contains {u} bolts and each box at R{c} contains {v}. How many bolts do these two records contain in total?",x*u+z*v)
        ][i%4]
        first = START+encode("Directory format: ID -> linked ID | count | PIN. First-column IDs are unique.\n")
        last = encode("\n"+ask+ASK)+END+encode("\n\n")
        yield dict(uid=f"records-{i}", task="records", kind=kind, gold=str(gold),cap=512,
                   ids=stretch(first, last, n, fillers, rng, targets))


def build(data, dst):
    global tok, max_bytes
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(data/"tokenizer.json"))
    assert encode("<｜begin▁of▁sentence｜><｜User｜>") == START
    assert encode("<｜Assistant｜></think>") == END and len(encode("\n")) == 1
    max_bytes = max(len(x.encode()) for x in tok.get_vocab())
    source = {"longbench-v2.json":"15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
              "gsm8k.jsonl":"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
              "tokenizer.json":"cd050be35cae877f8f0aa847f45aa87e23835a56ca32b29b28545597852784e5"}
    for name, sha in source.items():
        assert digest((data/name).read_bytes()) == sha, name
    docs = json.loads((data/"longbench-v2.json").read_bytes())
    assert len(docs)==503
    counts = collections.Counter()
    sizes = collections.Counter()
    seen = set()
    dst.mkdir(exist_ok=True, parents=True)
    with gzip.open(dst/"cases.jsonl.gz", "xb", compresslevel=2) as out:
        def save(sample):
            uid = sample["uid"]
            assert uid not in seen
            seen.add(uid)
            n = len(sample["ids"])
            assert 8192<=n<=MAX_N and n%64==0
            counts[sample["task"]]+=1
            sizes[sample["task"]]+=n
            out.write((json.dumps(sample,separators=(",",":"))+"\n").encode())
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            for i, result in enumerate(pool.map(lb, docs)):
                if result:
                    save(result)
                if i % 50 == 0:
                    print("documents",i,counts,flush=True)
        del docs
        for fn in (records(), gsm_cases(data/"gsm8k.jsonl")):
            for i, sample in enumerate(fn):
                save(sample)
                if i%96==0:
                    print("constructed",i,counts,flush=True)
    result=dict(inputs=source,counts=dict(counts),tokens=dict(sizes),
                packed_sha=digest((dst/"cases.jsonl.gz").read_bytes()))
    print(result)
    (dst/"manifest.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    build(args.data,args.dest)
