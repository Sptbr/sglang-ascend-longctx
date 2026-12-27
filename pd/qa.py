import os
"""Deterministic paired DSA probe. No sampled answers in the prompts."""
import concurrent.futures as cf
import hashlib, json, random, re, sys, time, urllib.request
from tokenizers import Tokenizer
tok=Tokenizer.from_file(os.path.join(os.environ["MODEL_PATH"],"tokenizer.json"))
def enc(text):
    return tok.encode(text,add_special_tokens=False).ids
def question(i):
    rng=random.Random(8443+i)
    n=[49152,65536,131072][(i//8) % 3] if i < 24 else [49153,65537,131073][i-24]
    name=lambda: "R"+str(rng.randrange(200000,300000))
    items=rng.sample(range(10000,99999),4)
    a,b,c,d=["R"+str(x) for x in items]
    x,y,z=[rng.randrange(15,90) for _ in range(3)]
    code=rng.randrange(10000,100000)
    mode=i%4
    if mode==0:
        q=f"What is the PIN of the record linked from {a}?"
        ans=code
    elif mode==1:
        q=f"What is the sum of the counts at {a} and {c}, minus the count at {b}?"
        ans=x+z-y
    elif mode==2:
        q=f"Start at {a}. Follow exactly three links. What is the PIN there?"
        ans=code+121
    else:
        q=f"At {a} each box has {i%5+3} bolts and at {c} each box has {i%7+2} bolts. The counts are numbers of boxes. How many bolts are there in total at those two locations?"
        ans=x*(i%5+3)+z*(i%7+2)
    row=lambda k,t,v,p: f"{k} -> {t} | count {v} | PIN {p}\n"
    rows=[row(a,b,x,code-7),row(b,c,y,code),row(c,d,z,code+12),row(d,a,44,code+121)]
    assert enc("<\uff5cbegin\u2581of\u2581sentence\uff5c><\uff5cUser\uff5c>")==[0,128803]
    assert enc("<\uff5cAssistant\uff5c></think>")==[128804,128799]
    front=[0,128803]+enc("The following directory contains records in the format ID -> linked ID | count | PIN. Each ID occurs once in the first column.\n")
    end=enc("\n"+q+" Show your work briefly and put your final integer answer in \\boxed{} at the end.")+[128804,128799]+enc("\n\n")
    rng.shuffle(rows)
    # Disjoint first-column ranges for distractors and targets. Complete all records.
    m=n-len(front)-len(end)
    blocks=[enc(r) for r in rows]
    left=m-sum(map(len,blocks))
    fill=[]
    boundaries=[0]
    j=0
    while len(fill)<left:
        s=enc(row("R"+str(100000+j),name(),rng.randrange(10,99),rng.randrange(10000,99999)))
        if len(fill)+len(s)>left: break
        fill.extend(s)
        boundaries.append(len(fill))
        j+=1
    gaps=[boundaries[round(j*u/5)] for u in range(1,5)]
    # Split on whole rows even when token lengths vary.
    data=[]
    prev=0
    for index,block in zip(gaps,blocks):
        data+=fill[prev:index]+block
        prev=index
    data+=fill[prev:]
    data+=enc("\n")*(m-len(data))
    ids=front+data+end
    assert len(ids)==n
    return ids,dict(id=i,n=n,kind=["link","balance","chain","boxes"][mode],records=rows,question=q,gold=str(ans))
def run(i):
    ids,out=question(i)
    body=json.dumps(dict(input_ids=ids,stream=False,sampling_params=dict(temperature=0,max_new_tokens=512))).encode()
    t=time.monotonic()
    request=urllib.request.Request("http://127.0.0.1:26688/generate",body,{"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=600) as r: event=json.load(r)
    meta=event["meta_info"]
    assert meta["prompt_tokens"]==out["n"]
    answer=event["text"].strip()
    clean=answer.replace(",","").replace("**","").strip()
    boxes=re.findall(r"\\boxed\s*\{\s*(-?\d+)\s*\}",clean)
    tail=re.search(r"(?<![\w.])(-?\d+)(?:[\s.$\\)\]}]*)$",clean)
    value=boxes[-1] if boxes else tail[1] if tail and meta["completion_tokens"]<512 else None
    out.update(answer=answer,ids=event.get('output_ids'),finish=meta.get('finish_reason'),tokens=meta["completion_tokens"],correct=value==out["gold"],
               parsed=value is not None,pred=value,boxed=bool(boxes),elapsed=round(time.monotonic()-t,3),
               digest=hashlib.sha256(body).hexdigest())
    print(json.dumps(out,ensure_ascii=False),flush=True)

import sys,time
started=time.monotonic()
if __name__=="__main__":
    with cf.ThreadPoolExecutor(4) as e:
        list(e.map(run,range(int(sys.argv[1]),int(sys.argv[2]))))

print(time.monotonic()-started,file=sys.stderr)
