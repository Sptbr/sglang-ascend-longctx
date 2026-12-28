"""Paired, intention-to-score summaries. Only compare complete matching plans."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np

from compare import write, require
from scale_run import score

GROUPS = ("fv", "exact", "reuse", "half", "both", "repeat")
OPTIONAL = ("wideb",)
PAIRS = (("fv","repeat"), ("fv","exact"), ("fv","both"),
         ("fv","wideb"), ("exact","wideb"),
         ("exact","reuse"), ("exact","half"), ("exact","both"),
         ("reuse","both"), ("half","both"))
PRIMARY = (("exact","reuse"), ("exact","half"), ("exact","both"))


def read(root, group, counts):
    repeat=group=="repeat"
    folder=root/("fv" if repeat else group)
    lines=(folder/("repeat.jsonl" if repeat else "scale.jsonl")).read_bytes().splitlines()
    data=[json.loads(line) for line in lines]
    n=128 if repeat else sum(counts.values())
    require(len(data)==n, "Incorrect count: "+group)
    if not repeat:
        require(Counter(r["task"] for r in data)==counts, "Wrong task mix")
    rows={r["order"]:r for r in data}
    require(set(rows)==set(range(n)), "Missing or duplicated orders")
    for key in ("digest","uid"):
        require(len({r[key] for r in data})==n,"Duplicate "+key)
    for r in data:
        require(r["reason"] in ("stop","length") and 0<r["tokens"]<=r["cap"]
                and r["e2e_s"]>=r["ttft_s"]>0 and 8192<=r["n"]<=131072,
                "Invalid timing or completion")
        observed=score(r,r["answer"],r["limited"])
        require(all(r[k]==v for k,v in observed.items()),"Scorer drift")
    log=(folder/"run.log").read_text(encoding="utf-8")
    timings=re.findall(r"^QA_DONE (\d+) ([\d.]+) \d+$",log,re.M)
    times=[float(t) for length,t in timings if int(length)==n]
    require("EXIT 0 " in log and "FAILED" not in log and len(times)==1
            and times[0]>0, "Incomplete, failed or resumed run: "+group)
    return rows, times[0]


def paired(a,b):
    require(len(a)==len(b), "Unequal sample sizes")
    for x,y in zip(a,b):
        for key in ("uid","order","task","kind","gold","n","digest","cap"):
            require(x[key]==y[key],"Different "+key)
        record={k:x[k] for k in ("uid","order","task","kind","n","digest","gold")}
        for prefix,row in (("base",x),("opt",y)):
            for key in ("correct","limited","parsed","tokens","pred","reason","loop"):
                record[prefix+"_"+key]=row[key]
        record["same_text"]=x["answer"]==y["answer"]
        record["change"]=int(y["correct"])-int(x["correct"])
        yield record


def exact_p(lost, won):
    n=lost+won
    # Exact two-sided conditional McNemar test, including the observed tails.
    return min(1.0,(2*sum(math.comb(n,x) for x in range(min(lost,won)+1)))/(1<<n))


def paired_ci(rows):
    # Resample whole paired items within each task, holding task weights fixed.
    # The delta is discrete, so multinomial counts reproduce the bootstrap.
    rng=np.random.default_rng(78041)
    trials=np.zeros(20000,dtype=np.int64)
    for key in sorted({r["task"] for r in rows}):
        c=Counter(r["change"] for r in rows if r["task"]==key)
        n=sum(c.values())
        dist=rng.multinomial(n,[c[-1]/n,c[0]/n,c[1]/n],size=len(trials))
        trials+=dist[:,2]-dist[:,0]
    return 100*np.percentile(trials,[2.5,97.5])/len(rows)


def summarize(rows):
    n=len(rows)
    sums=lambda k:sum(int(r[k]) for r in rows)
    a,b=sums("base_correct"),sums("opt_correct")
    lost=sum(r["change"]==-1 for r in rows)
    won=sum(r["change"]==1 for r in rows)
    lo,hi=paired_ci(rows)
    return dict(n=n,base=a,opt=b,base_pct=100*a/n,opt_pct=100*b/n,
                delta_pp=100*(b-a)/n,low_pp=lo,high_pp=hi,
                lost=lost,won=won,lost_pct=100*lost/n,won_pct=100*won/n,
                lost_if_correct_pct=100*lost/a if a else None,
                won_if_wrong_pct=100*won/(n-a) if a<n else None,
                lost_unparsed=sum(r["change"]==-1 and not r["opt_parsed"] for r in rows),
                lost_at_cap=sum(r["change"]==-1 and r["opt_limited"] for r in rows),
                same_text=sums("same_text"),
                base_unparsed=n-sums("base_parsed"),opt_unparsed=n-sums("opt_parsed"),
                base_limit=sums("base_limited"),opt_limit=sums("opt_limited"),
                base_loops=sums("base_loop"),opt_loops=sums("opt_loop"),
                p=exact_p(lost,won),p_holm=None)


def slices(items):
    yield "all",items
    for name in sorted({i["task"] for i in items}):
        yield name,[i for i in items if i["task"]==name]
    for length in (16,32,48,64,128):
        rows=[i for i in items if i["n"]==length*1024 and i["task"]!="lb"]
        if rows:
            yield str(length)+"K",rows
    for label,lo,hi in (("lb_short",8,48),("lb_mid",48,96),("lb_long",96,129)):
        rows=[i for i in items if i["task"]=="lb" and lo*1024<=i["n"]<hi*1024]
        if rows:
            yield label,rows


def holm(primary):
    last=0.
    for idx,r in enumerate(sorted(primary,key=lambda x:x["p"])):
        last=max(last,min(1.,r["p"]*(len(primary)-idx)))
        r["p_holm"]=last


def main(root,names,out):
    counts=json.loads((root/"packed/manifest.json").read_bytes())["counts"]
    loaded={}
    metrics=[]
    for name in names:
        data,seconds=read(root,name,counts)
        loaded[name]=data
        rows=list(data.values())
        tpots=[r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
        metrics.append(dict(group=name,n=len(rows),elapsed_s=seconds,
                            e2e_s=mean(r["e2e_s"] for r in rows),
                            ttft_s=mean(r["ttft_s"] for r in rows),
                            tpot_ms=mean(tpots) if tpots else None,tpot_count=len(tpots),
                            out_tok_s=sum(r["tokens"] for r in rows)/seconds,
                            correct_min=60*sum(r["correct"] for r in rows)/seconds))
    total=[]
    primary=[]
    for x,y in PAIRS:
        if x not in loaded or y not in loaded:
            continue
        a,b=loaded[x],loaded[y]
        n=len(b)
        require(len(a)==n or (y=="repeat" and len(a)>=n),"Unequal plan sizes")
        pairs=list(paired([a[i] for i in range(n)],[b[i] for i in range(n)]))
        write(out,x+"_to_"+y+".csv",pairs)
        for tag,group in slices(pairs):
            row=dict(before=x,after=y,subset=tag,**summarize(group))
            total.append(row)
            if tag=="all":
                print(x,y,n,row["base"],row["opt"],row["lost"],row["won"],
                      "delta %.2f [%.2f, %.2f]"%(row["delta_pp"],row["low_pp"],row["high_pp"]))
                if (x,y) in PRIMARY:
                    primary.append(row)
    if len(primary)==len(PRIMARY):
        holm(primary)
    if total:
        write(out,"quality.csv",total)
    write(out,"qa_timing.csv",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--groups",nargs="+",choices=GROUPS+OPTIONAL,default=GROUPS)
    args=p.parse_args()
    main(args.root,args.groups,args.output)
