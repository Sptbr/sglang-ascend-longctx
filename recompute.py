"""Offline replay of the archived CPU-side analysis. No cluster access."""
import tempfile,shutil,sys,os,zipfile,subprocess,json,hashlib,math,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def check(flag,where):
    if not flag:
        raise ValueError(str(where))
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))
def same(a,b):
    if a==b:
        return True
    try:
        return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-13)
    except ValueError:
        return False

def run(source,work):
    original=source/'PD_exact'
    exp=work/'PD_exact'
    shutil.copytree(original,exp,ignore=shutil.ignore_patterns('analysis','datasets','*.docx','__pycache__'))
    with zipfile.ZipFile(source/'code/pd-e35233d.zip') as z:
        check(all(k.startswith('pd/') and '..' not in k and '\\' not in k for k in z.namelist()),'Unexpected code layout')
        z.extractall(work/'sglang-ascend-longctx')
    # Keep the original pilot script intact. Check the exported bytes and the
    # original deployment hash separately for the address-redacted launcher.
    stats=json.loads((HERE/'twinb-digests.json').read_bytes())
    pilot=exp/'pilot_compare.py'
    text=pilot.read_text(encoding='utf8')
    original_test="assert hashlib.sha256(p.read_bytes()).hexdigest() in trace,(host,p.name)"
    check(text.count(original_test)==1,'Unexpected pilot version')
    revised_test="""entry = export_hashes[p.name]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == entry['stored'],(host,p.name)
            assert entry['recorded'] in trace,(host,p.name)"""
    check(set(stats)=={p.name for p in (exp/'twinb').glob('*.patch')}|{'launch.sh'},'Pilot files')
    (exp/'archived_pilot.py').write_text("export_hashes="+repr(stats)+"\n"+text.replace(original_test,revised_test),encoding='utf8')
    for args in (['archived_pilot.py','twinb','9'],['analyze.py','exact','wideb','--verify']):
        subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=exp,check=True)
    refs=sorted((original/'analysis').rglob('*.csv'))
    check(len(refs)==24,'Incomplete original table list')
    for f in refs:
        results=exp/f.relative_to(original)
        a,b=table(f),table(results)
        check(len(a)==len(b),f)
        for i,(x,y) in enumerate(zip(a,b)):
            check(len(x)==len(y) and all(same(g,h) for g,h in zip(x,y)),(f,i))
    print('All 24 analysis tables reproduced from the recovered inputs and results.')
if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python recompute.py <recovered folder>')
    with tempfile.TemporaryDirectory(prefix="pd-recompute-") as tmp:
        run(Path(sys.argv[1]).resolve(),Path(tmp))

