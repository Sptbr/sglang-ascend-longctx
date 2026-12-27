"""Stream a fixed QA plan. Designed for the local SGLang router on the test host."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import threading
import time
from urllib.request import Request, urlopen

SEED = 588317


def prepare_choice(row, ids):
    # Move five tokens from the instruction to an assistant answer cue.
    # Keep all document/option tokens and the original CP-aligned length.
    if row["task"] == "lb":
        if ids[2:11] != [8158,270,2502,3022,305,3287,270,3417,339] or ids[-3:] != [128804,128799,271]:
            raise ValueError("Unexpected choice template or tokenizer")
        ids[2:11] = [8158,270,3022,339]  # Read the material.
        ids.extend([671,2455,3287,344,343])  # The best answer is (
        row["cap"] = 8


def score(row, text, limited):
    clean = text.strip().replace("**", "")
    if row["task"]=="lb":
        # The request ends with an open parenthesis. Require an unambiguous
        # first choice, terminated by a close parenthesis or end of string.
        m=re.match(r"^\(?([A-D])\s*(?:\)|[.。]?$)", clean, re.I)
        pred=m[1].upper() if m else None
    else:
        clean = clean.replace(",", "")
        boxes = re.findall(r"\\boxed\s*\{\s*(-?\d+)\s*\}", clean)
        tail = re.search(r"(?<![\w.])(-?\d+)(?:[\s.$\\)\]}]*)$", clean)
        pred = boxes[-1] if boxes else tail[1] if tail and not limited else None
    return dict(pred=pred, correct=pred==row["gold"], parsed=pred is not None,
                loop=bool(re.match(r"^(.{1,8}?)\1{7,}",text.strip(),re.S)))


def request(line, url, order):
    row=json.loads(line)
    ids=row.pop("ids")
    prepare_choice(row, ids)
    body=json.dumps(dict(input_ids=ids, stream=True,
                         sampling_params=dict(temperature=0, max_new_tokens=row["cap"])),
                    separators=(",",":")).encode()
    row.update(order=order,n=len(ids),digest=hashlib.sha256(body).hexdigest())
    t0=time.perf_counter()
    first=None
    last=None
    latest=None
    ended=False
    with urlopen(Request(url,body,{"Content-Type":"application/json"}),timeout=900) as res:
        for event in res:
            event=event.strip()
            if not event or event.startswith(b":"):
                continue
            if event.startswith(b"data:"):
                event=event[5:].strip()
            if event==b"[DONE]":
                ended=True
                break
            packet=json.loads(event)
            if "error" in packet:
                raise RuntimeError(str(packet["error"])[:240])
            meta=packet.get("meta_info",{})
            if meta.get("completion_tokens",0)>0:
                last=time.perf_counter()
                if first is None:
                    first=last
                latest=packet
    if not ended or latest is None:
        raise RuntimeError("Incomplete stream for "+row["uid"])
    meta=latest["meta_info"]
    tokens=meta["completion_tokens"]
    reason=meta.get("finish_reason") or {}
    if not (meta.get("prompt_tokens")==len(ids) and 0<tokens<=row["cap"]
            and reason.get("type") in ("stop","length")):
        raise RuntimeError(str((row["uid"],meta.get("prompt_tokens"),tokens,reason)))
    text=latest["text"]
    limited=reason["type"]=="length" or tokens>=row["cap"]
    row.update(tokens=tokens, answer=text, limited=limited, reason=reason["type"],
               ttft_s=first-t0, e2e_s=last-t0, tpot_ms=(last-first)*1000/(tokens-1) if tokens>1 else None)
    row.update(score(row,text,limited))
    return row


def run(args):
    manifest=json.loads((args.data/"manifest.json").read_bytes())
    packed=args.data/"cases.jsonl.gz"
    assert hashlib.sha256(packed.read_bytes()).hexdigest()==manifest["packed_sha"]
    with gzip.open(packed,"rb") as f:
        rows=f.readlines()
    assert len(rows)==sum(manifest["counts"].values())
    random.Random(SEED).shuffle(rows)
    if args.limit:
        rows=rows[:args.limit]
    out=args.dest
    skip=set()
    if args.resume and out.exists():
        for line in out.read_bytes().splitlines():
            saved=json.loads(line)
            i=saved["order"]
            assert saved["uid"]==json.loads(rows[i])["uid"] and i not in skip
            skip.add(i)
    started=time.monotonic()
    error_count=0
    total=len(skip)
    print("BEGIN",len(rows),total,int(time.time()),flush=True)
    lock=threading.Lock()
    with out.open("ab" if skip else "xb") as stream:
        def one(i, line):
            nonlocal total
            result=request(line,args.url,i)
            with lock:
                stream.write((json.dumps(result,ensure_ascii=False)+"\n").encode())
                stream.flush()
                total+=1
                if total<=4 or total%32==0:
                    print("QA",total,len(rows),round(time.monotonic()-started,2),flush=True)
        with ThreadPoolExecutor(max_workers=args.clients) as workers:
            jobs={workers.submit(one,i,line): i for i,line in enumerate(rows) if i not in skip}
            for job in as_completed(jobs):
                try:
                    job.result()
                except Exception as e:
                    print("FAILED",jobs[job],repr(e)[:320],flush=True)
                    error_count+=1
                    if error_count>=4:
                        for other in jobs:
                            other.cancel()
                        raise
    if total!=len(rows) or error_count:
        raise RuntimeError((total,len(rows),error_count))
    print("QA_DONE",total,round(time.monotonic()-started,5),int(time.time()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--url",default="http://127.0.0.1:26688/generate")
    p.add_argument("--clients",type=int,default=4)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
