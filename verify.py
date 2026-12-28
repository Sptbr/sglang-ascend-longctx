"""Verify a checked-out snapshot and recompute the latest paired results, offline."""
import csv,hashlib,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok,info):
    if not ok:
        raise ValueError(info)
def read(p):
    with (root/p).open(encoding="utf-8-sig",newline='') as f:
        return list(csv.DictReader(f))
def equal(got,want,label):
    check(math.isclose(got,float(want),rel_tol=1e-8,abs_tol=1e-8),label)
def verify():
    paths=set()
    for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        digest,path=line.split('  ',1)
        file=root/path
        check(file.resolve().is_relative_to(root) and path not in paths,path)
        check(hashlib.sha256(file.read_bytes()).hexdigest()==digest,'Checksum mismatch '+path)
        paths.add(path)
    print('Verified',len(paths),'files')
    index=read('tables.csv')
    check(len(index)==119,'Expected 119 source tables')
    for entry in index:
        check(len(read('data/'+entry['source']))==int(entry['rows']),entry['source'])
    analysis='data/PD_exact/analysis/'
    batches=read('details/fixed_batches.csv')
    records=read('details/fixed_requests.csv')
    check(len(batches)==51 and len(records)==864,'Fixed sample size')
    fixed_text={(r['group'],r['batch'],int(r['i'])):r for r in read(analysis+'fixed_text.csv')}
    check(len(fixed_text)==864,'Text index')
    for entry in batches:
        g,b=entry['group'],entry['batch']
        sub=[r for r in records if r['group']==g and r['batch']==b]
        check(len(sub)==int(entry['completed']) and len(sub)>0,b)
        check(sum(int(r['output_tokens']) for r in sub)==int(entry['total_output_tokens']),b)
        check(sum(int(r['input_tokens']) for r in sub)==int(entry['total_input_tokens']),b)
        for i,r in enumerate(sub):
            check((g,b,i) in fixed_text and int(r['i'])==i,b)
        equal(int(entry['total_output_tokens'])/float(entry['duration']),entry['output_throughput'],b)
    for group in ['exact','wideb']:
        paired=read(analysis+group+'/pairs.csv')
        check(len(paired)==17,'Paired batch count')
        for row in read(analysis+group+'/pooled.csv'):
            case=row['load']
            def keep(c,n):
                return case=='all' or (case=='single')==(int(c)==int(n))
            rates=[]
            for label,g in [('base','fv'),('opt',group)]:
                bs=[r for r in batches if r['group']==g and keep(r['max_concurrency'],r['completed'])]
                n=sum(int(r['completed']) for r in bs)
                tokens=sum(int(r['total_output_tokens']) for r in bs)
                check(n==int(row['requests']) and tokens==int(row['output_tokens']),case)
                rate=tokens/sum(float(r['duration']) for r in bs)
                rates.append(rate)
                equal(rate,row[label+'_rate'],case)
                for metric,field,div in [('e2e_s','mean_e2e_latency_ms',1000),('ttft_s','mean_ttft_ms',1000),('tpot_ms','mean_tpot_ms',1)]:
                    equal(sum(float(b[field])*int(b['completed']) for b in bs)/(n*div),row[label+'_'+metric],metric)
            gain=100*(rates[1]/rates[0]-1)
            passes=sum(float(r['gain_pct'])>=30 and float(r['opt_tpot_ms'])<=30 for r in paired if keep(r['c'],r['n']))
            equal(gain,row['gain_pct'],case)
            check(passes==int(row['passes']),case)
            print(f'{group} {case}: {n} requests, {tokens} output tokens, {rates[0]:.2f} -> {rates[1]:.2f} tok/s, {gain:+.2f}%, {passes}/{row["rounds"]} passes')
    qa=read('details/qa.csv')
    plan={r['uid']:r['digest'] for r in read(analysis+'input_checks.csv')}
    check(len(plan)==1084 and len(qa)==6504 and len(read('details/qa_controls.csv'))==181,'QA counts')
    scored={}
    for g in ['fv','exact','wideb','reuse','half','both']:
        items=[r for r in qa if r['group']==g]
        check(len(items)==1084 and {r['uid']:r['digest'] for r in items}==plan,g)
        scored[g]={r['uid']:int(r['correct']=='True') for r in items}
        timing=next(r for r in read(analysis+'qa_timing.csv') if r['group']==g)
        total=sum(scored[g].values())
        equal(total*60/float(timing['elapsed_s']),timing['correct_min'],g+' correct/min')
        equal(sum(int(r['tokens']) for r in items)/float(timing['elapsed_s']),timing['out_tok_s'],g+' tokens/sec')
        print(f'{g}: {total}/1084 correct')
    for row in read(analysis+'quality.csv'):
        if row['subset']!='all' or row['after']=='repeat':
            continue
        a,b=scored[row['before']],scored[row['after']]
        check(sum(a.values())==int(row['base']) and sum(b.values())==int(row['opt']),'QA total')
        check(sum(a[i]>b[i] for i in plan)==int(row['lost']),'QA lost')
        check(sum(a[i]<b[i] for i in plan)==int(row['won']),'QA won')
    print('Paired quality and timing checks passed.')
if __name__=='__main__':
    verify()

