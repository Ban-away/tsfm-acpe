"""One worker per released GPU. Never replace a terminal outcome."""
from pathlib import Path
import os,json,sys,subprocess as sp,fcntl,time,hashlib,shutil,traceback
S=Path('/root/autodl-tmp/code/scripts/three_state_c0')
R=S.parents[1]/'runs/ablation_main_20261217'
T=R/'T19_multiseed'
D=R/'T21_noncross_round7_DS08c'
Q=R/'codex_tail_20261221'
PY='/root/miniconda3/bin/python'
seeds=[123,456,789,2024]
head='5f7c72a497b670d354c66438eedcc45de47376b5'
hashes={'t19_runner.py':'4c62e71a22cadaafb0ac79b5e118fe6db355f871611b8f6b509eb1248c9dbbab','t21_noncross_runner.py':'38ee13f647d01a115dd518971851c5e3978427cc28f60ccffe2b27bc5c072f6d','p0_ncm.py':'8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23'}
def check():
    assert sp.check_output(['git','-C',str(S),'rev-parse','HEAD'],text=True).strip()==head
    for f,h in hashes.items(): assert hashlib.sha256((S/f).read_bytes()).hexdigest()==h,f
    a=json.loads((T/'CODEX_RELEASED').read_text())
    assert a['version']==head and a['seeds']==seeds and set(a['arms'])=={'full','no'} and {'HPT','HPTLPT'}<=set(a['variants'])
def plan(g):
    seed=seeds[g]
    v,a=('HPT','full') if g==1 else ('HPTLPT','no')
    yield T,f't19_{v}_{a}_s{seed}',[S/'t19_runner.py','--variant',v,'--arm',a,'--unit-holdout','--noncross-flight','--seed',str(seed)]
    for arm in ['full','no']:
        yield D,f'nc_DS08c_{arm}_s{seed}',[S/'t21_noncross_runner.py','--dataset','DS08c','--arm',arm,'--seed',str(seed)]
def proc():
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try: xs=p.read_bytes().decode(errors='replace').strip(chr(0)).split(chr(0))
        except OSError: continue
        if len(xs)>1 and 'python' in Path(xs[0]).name and Path(xs[1]).name in ('t19_runner.py','t19_ms_launcher.py','t21_noncross_runner.py','t19_recover_no3.py','p0_ncm.py'):
            yield xs
def busy(g):
    if any('t19_recover_no3.py' in x[1] or ('--gpu' in x and x[x.index('--gpu')+1]==str(g)) for x in proc()):return True
    s=sp.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    mem,util=map(int,s.strip().split(','))
    return mem>=500 or util>5 or shutil.disk_usage(R).free<5*1024**3
def idle(g):
    count=0
    while count<2:
        try: count=0 if busy(g) else count+1
        except Exception as e: print(e); count=0
        if count<2: time.sleep(20)
def record(t,status,**kw):
    d=dict(tag=t,status=status,time=time.strftime('%F %T'),**kw)
    print(d,flush=True)
    with (Q/'events.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
def run(g,d,t,args):
    ok=d/'per_seed'/f'{t}.json';fail=d/'per_seed'/f'{t}.FAILED.json'
    if ok.exists() or fail.exists():return record(t,'preserved')
    idle(g)
    check()
    if ok.exists() or fail.exists():return record(t,'preserved')
    lock=d/('.lock_'+t)
    if lock.exists():
        if d==T and not any('t19_runner.py' in x[1] and '--seed' in x and x[x.index('--seed')+1]==str(seeds[g]) for x in proc()):
            assert not list(lock.iterdir()) and lock.stat().st_mtime < (Q/'plan.json').stat().st_mtime
            lock.rename(Q/('interrupted_lock_'+t))
        else:return record(t,'unexpected_lock')
    if ok.exists() or fail.exists():return record(t,'preserved')
    cmd=[PY,*map(str,args),'--gpu',str(g),'--out-dir',str(d)]
    log=d/'logs'/f'{t}.codex_resume.log'
    with log.open('x') as out:
        record(t,'started',gpu=g,cmd=cmd)
        rc=sp.call(cmd,cwd=S,env=dict(os.environ,PYTHONPATH='/root/autodl-tmp/code/src'),stdout=out,stderr=sp.STDOUT)
    if fail.exists():
        j=json.loads(fail.read_text());return record(t,j.get('status','failed'),rc=rc,epoch=j.get('diverged_epoch'))
    if not ok.exists():return record(t,'missing_terminal',rc=rc)
    j=json.loads(ok.read_text());c=json.loads((d/'configs'/f'{t}.json').read_text())
    files=[d/'raw_scores'/f'{t}.npz',d/'checkpoints'/f'{t}.head.pt',d/'checkpoints'/f'{t}.encoder.pt']
    valid=all(f.is_file() and f.stat().st_size>0 for f in files) and t in json.loads((d/'first42_expected.json').read_text())['items']
    if d==D:
        valid=valid and c['strict_stats']['stats_sha256'].startswith('ada5e9dc56f91139') and c['args']['official_split'] and c['args']['noncross_flight']
    record(t,'success' if valid and not rc else 'review_artifacts',rc=rc,score=j.get('composite5'))
if __name__=='__main__':
    check()
    tags=[t for g in range(4) for _,t,_ in plan(g)]
    assert len(set(tags))==12
    if sys.argv[1]=='prepare':
        assert not any('t19_recover_no3.py' in x[1] for x in proc())
        for s in ['configs','logs','checkpoints','raw_scores','per_seed','summary']:(D/s).mkdir(parents=True,exist_ok=True)
        for f,j in [(Q/'plan.json',dict(tags=tags,hashes=hashes,version=head)),(D/'CODEX_RELEASED',dict(task='t21_noncross',datasets=['DS08c'],arms=['full','no'],seeds=seeds,version=head,released_at=time.strftime('%F %T'),scope='fixed stability extension; 42 failure retained, no replacements')),(D/'first42_expected.json',dict(tags=[t for t in tags if t.startswith('nc_')],items={}))]:
            with f.open('x') as out:json.dump(j,out,indent=2)
        print(tags,[busy(i) for i in range(4)])
    else:
        g=int(sys.argv[1]);assert g in range(4)
        l=(Q/f'worker{g}.lock').open('a')
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for d,t,args in plan(g):
            record(t,'scheduled',gpu=g)
            try: run(g,d,t,args)
            except Exception:
                record(t,'exception',detail=traceback.format_exc())
        record('gpu'+str(g),'chain_end')

