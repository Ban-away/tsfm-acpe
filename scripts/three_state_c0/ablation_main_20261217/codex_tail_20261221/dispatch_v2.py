"""One owner for the remaining approved runs. No change to a live trainer."""
from tail_queue import *
import math,collections
V=['HPTLPT','HPT','LPCHPC','HPC','ALL']
arms=['full','no']
jobs={}
for v in V:
    for arm in arms:
        for i,s in enumerate(seeds):
            jobs[f't19_{v}_{arm}_s{s}']=(T,i,[S/'t19_runner.py','--variant',v,'--arm',arm,'--unit-holdout','--noncross-flight','--seed',str(s)])
for i in range(4):
    for d,t,args in plan(i):
        if d==D:jobs[t]=(D,i,args)
early=[next(plan(g))[1] for g in range(4)]
diag=['trace42','replay123']
state=Q/'summary'/'dispatch_v2.json'
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=1))
    tmp.replace(p)
def verify():
    check()
    for d,task in [(T,'t19'),(D,'t21_noncross')]:
        a=read(d/'CODEX_RELEASED')
        assert a['task']==task and a['version']==head and set(a['seeds'])==set(seeds) and set(a['arms'])==set(arms)
        assert set(a['variants'])==set(V) if d==T else a['datasets']==['DS08c']
        with (d/'.manifest.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_SH)
            m=read(d/'first42_expected.json')
            assert sorted(m['tags'])==sorted(t for t,j in jobs.items() if j[0]==d)
            assert isinstance(m['items'],dict)
def result(t):
    d,i,args=jobs[t]
    p=d/'per_seed'/(t+'.json');b=d/'per_seed'/(t+'.FAILED.json')
    if b.exists():
        j=read(b)
        if p.exists():return 'review_conflict'
        return 'diverged' if j.get('status')=='diverged' and j.get('diverged_epoch') else 'review_failure'
    if not p.exists():return 'pending'
    j=read(p);c=read(d/'configs'/(t+'.json'))
    files=[d/'raw_scores'/(t+'.npz'),d/'checkpoints'/(t+'.head.pt'),d/'checkpoints'/(t+'.encoder.pt')]
    if not all(x.is_file() and x.stat().st_size>0 for x in files):return 'review_files'
    if not (j['arm']==t and j['seed']==seeds[i] and j['converged'] and math.isfinite(j['p1a_eval']['composite5'])):return 'review_result'
    with (d/'.manifest.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        item=read(d/'first42_expected.json')['items'].get(t,{})
    if item.get('config_hash')!=hashlib.sha256((d/'configs'/(t+'.json')).read_bytes()).hexdigest():return 'review_manifest'
    if d==T:
        if item.get('cross_flight_total')!=0 or not item.get('part_hash_3way') or not c['unit_holdout']:return 'review_split'
    else:
        a=c['args']
        if not (a['official_split'] and a['noncross_flight'] and a['strict_stats'] and a['no_film']==('_no_' in t) and c['strict_stats']['stats_sha256']=='ada5e9dc56f911393e6eba7029b93238b56e5e31dcaed60e0e39ccfb5c178c21' and item.get('sample_counts_match')):return 'review_split'
    return 'success'
def get(x,k):
    for i,w in enumerate(x):
        if w==k:return x[i+1]
        if w.startswith(k+'='):return w.split('=',1)[1]
def live():
    chains=set();cards=set();running={}
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            x=p.read_bytes().decode(errors='replace').rstrip(chr(0)).split(chr(0))
            if not x or 'python' not in Path(x[0]).name:continue
            f=next((Path(w).name for w in x[1:] if w.endswith('.py')),'')
            if f not in ('t19_runner.py','t19_ms_launcher.py','t21_noncross_runner.py','t19_recover_no3.py','p0_ncm.py','trace42.py','replay123.py'):continue
            g=get(x,'--gpu')
            if g is None:
                env=(p.parent/'environ').read_bytes().split(bytes([0]))
                g=next((b[21:].decode() for b in env if b.startswith(b'CUDA_VISIBLE_DEVICES=')),None)
            if g not in ['0','1','2','3']: cards.update(range(4));continue
            g=int(g);cards.add(g)
            if f=='t19_ms_launcher.py':chains.add(g);continue
            t=get(x,'--tag')
            if f=='t19_runner.py':t="t19_%s_%s_s%s"%(get(x,'--variant'),get(x,'--arm'),get(x,'--seed'))
            if f=='t21_noncross_runner.py':t="nc_%s_%s_s%s"%(get(x,'--dataset'),get(x,'--arm'),get(x,'--seed'))
            if f[:-3] in diag:t=f[:-3]
            if t:running[t]=g
        except (FileNotFoundError,ProcessLookupError):continue
    return chains,cards,running
def available():
    s=sp.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    return {i for i,m,u in [map(int,l.split(',')) for l in s.strip().splitlines()] if i in range(4) and m<500 and u<=5}
def snapshot(running):
    out={}
    for t in jobs:
        if t in running:out[t]='active';continue
        try:out[t]=result(t)
        except (KeyError,ValueError,TypeError,OSError):out[t]='review_incomplete'
    return out
def eligible(rows,chains):
    # A live original launcher owns its remaining T19 seed. DS08c is independent.
    return [t for t in list(dict.fromkeys(early+list(jobs))) if rows[t]=='pending' and
            (jobs[t][0]==D or jobs[t][1] not in chains)]
def choose(rows,chains,g):
    candidates=list(dict.fromkeys(eligible(rows,chains)))
    def key(t):
        d,i,_=jobs[t]
        return (d==D,t not in early,i!=g,'_no_' in t)
    return min(candidates,key=key,default=None)
def attempts(t):
    return len(list((Q/'attempts').glob(t+'.*.json')))
def reserve(t,g):
    f=Q/'attempts'/(t+'.'+str(time.time_ns())+'.json')
    with f.open('x') as out:json.dump(dict(tag=t,gpu=g,time=time.time()),out)
DIAGNOSTIC_IDLE_SECONDS = 20

def assigned(rows, chains):
    return not chains and all(rows[t] in ('success', 'diverged', 'active') for t in jobs)

def compute_cards():
    # A CUDA context can be idle while holding a card.
    def query(args):
        return sp.check_output(['nvidia-smi', args, '--format=csv,noheader,nounits'],
                               text=True, timeout=10).splitlines()
    uuids = {}
    for line in query('--query-gpu=index,uuid'):
        index, uuid = line.split(',')
        uuids[uuid.strip()] = int(index)
    return {uuids[line.strip()] for line in query('--query-compute-apps=gpu_uuid') if line.strip()}

def diagnostic_target(rows, ready):
    if rows['trace42'] == 'pending':
        return ('trace42', 2) if 2 in ready else None
    if rows['replay123'] != 'pending' or not ready:
        return None
    # Confirm the first diagnostic has actually reached the training loop.
    if rows['trace42'] == 'active':
        progress = Q/'trace42'/'batches.jsonl'
        if not progress.exists() or not progress.stat().st_size:
            return None
    elif not (Q/'trace42'/'outcome.json').exists():
        return None
    return 'replay123', ready[0]

def start(t,g):
    verify()
    chains,cards,active=live()
    if g in cards or t in active or g not in available():return
    env=dict(os.environ,PYTHONPATH='/root/autodl-tmp/code/src',CUDA_VISIBLE_DEVICES=str(g))
    if t in diag:
        if not assigned(snapshot(active), chains) or g in compute_cards():
            return
        if t == 'trace42' and g != 2:
            return
        if attempts(t) or (Q/t/'outcome.json').exists():
            return
        env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        d=Q/t;log=d/'run.log'
        if log.exists():return
        args=(' --exp finetune --ep 300 --dataset DS08c --noncross-flight --strict-stats --p1a --seed 42 --tag diagnostic_DS08c_no42 --save-ckpt full --official-split --no-film' if t=='trace42' else '--variant HPTLPT --arm full --seed 123 --unit-holdout --noncross-flight').split()
        args.insert(0,Q/(t+'.py'))
        env['PYTHONPATH']=str(S)+':'+env['PYTHONPATH']
    else:
        d,i,args=jobs[t]
        if (d==T and i in chains) or result(t)!='pending':return
        if d==D and any(R.glob('T21_noncross*/per_seed/'+t+'.*.json')):raise ValueError('prior DS artifacts')
        lock=d/('.lock_'+t)
        if lock.exists():
            if lock.is_symlink() or not lock.is_dir() or any(lock.iterdir()):raise ValueError('unrecognized lock')
            if lock.stat().st_mtime>time.time()-30:return
            if t in live()[2]:return
            lock.rename(Q/'attempts'/(t+'.stale.'+str(time.time_ns())))
        if d==D:
            inner=d/'logs'/(t+'.log')
            if inner.exists():shutil.copy2(inner,Q/'attempts'/(t+'.previous.'+str(time.time_ns())+'.log'))
        log=d/'logs'/(t+'.codex_resume.log')
        if log.exists():log=d/'logs'/(t+'.'+str(time.time_ns())+'.codex_resume.log')
    cmd=[PY,*map(str,args),'--gpu',str(g),'--out-dir',str(d)]
    reserve(t,g)
    with log.open('x') as out:
        p=sp.Popen(cmd,cwd=S,env=env,stdout=out,stderr=sp.STDOUT,start_new_session=True)
    record(t,'started' if t in jobs else 'diagnostic_started',gpu=g,pid=p.pid,log=str(log))
    return p
def classify_diag(t):
    j=Q/t/'outcome.json'
    if j.exists():return read(j)['status']
    if (Q/t/'run.log').exists():return 'review_diagnostic'
    return 'pending'
def finish_diag(t,rc):
    d=Q/t
    status='review_diagnostic'
    if t=='trace42':
        if rc==3 and (d/'batches.jsonl').exists() and read_last(d/'batches.jsonl').get('bad'):status='nonfinite_located'
        if rc==0 and 'No nonfinite value reproduced through epoch 69' in (d/'run.log').read_text(errors='replace'):status='not_reproduced'
    elif (d/'replay.json').exists():
        data=read(d/'replay.json')
        if len(data)==12:status='bitwise_match' if rc==0 and all(x['exact'] for x in data.values()) else 'replay_difference'
    write(d/'outcome.json',dict(status=status,rc=rc))
    record(t,'diagnostic_exit',rc=rc,outcome=status)
def read_last(p):
    with p.open() as f:return json.loads(collections.deque(f,maxlen=1)[0])
def monitor(test=False, diagnostics_only=False):
    idle_since = {}
    children={};prev=set();prior={}
    while True:
        try:
            verify()
            for t,(g,p) in list(children.items()):
                rc=p.poll()
                if rc is None:continue
                del children[t]
                if t in diag:finish_diag(t,rc)
                else:record(t,'returned',rc=rc,gpu=g)
            chains,cards,running=live()
            for t,(g,p) in children.items():running[t]=g;cards.add(g)
            rows=snapshot(running)
            free=available()-cards
            ready=sorted(prev&free)
            prev=free
            for t,v in rows.items():
                if v=='pending':
                    if attempts(t)>=2: rows[t]='review_retry_limit'
                    elif any((jobs[t][0]/'checkpoints'/(t+suffix)).exists() for suffix in ['.encoder.pt','.head.pt']) or (jobs[t][0]/'raw_scores'/(t+'.npz')).exists():
                        rows[t]='review_partial_result'
            for t in diag:rows[t]='active' if t in running else classify_diag(t)
            snap=dict(time=time.strftime('%F %T'),pid=os.getpid(),chains=sorted(chains),active=running,idle=sorted(free),counts=dict(collections.Counter(rows[t] for t in jobs)),rows=rows)
            if test:
                print({k:v for k,v in snap.items() if k!='rows'})
                print('eligible',eligible(rows,chains));return
            if not diagnostics_only:
                write(state,snap)
                for t,v in rows.items():
                    if prior.get(t)!=v and v not in ('active','pending'):
                        record(t,v)
                prior=rows.copy()
            formal = bool(chains or any(rows[t] in ('pending','active') for t in jobs))
            diag_done = all(rows[t] not in ('pending','active') for t in diag)
            if diag_done and (diagnostics_only or not formal):
                if not diagnostics_only:
                    record('dispatch','complete',counts=snap['counts'])
                return
            # This mode coexists with an already running v2 parent. It has no
            # authority to launch formal jobs or write the parent's heartbeat.
            if diagnostics_only and not children and not any(rows[t]=='pending' for t in diag):
                return
            has_space = shutil.disk_usage(R).free >= 5*1024**3
            if has_space and not diagnostics_only:
                for g in ready:
                    t=choose(rows,chains,g)
                    if not t or t in children:
                        continue
                    p=start(t,g)
                    if p is not None:
                        children[t]=(g,p)
                        rows[t]='active'
                        prev.discard(g)
                        free.discard(g)
            if has_space and assigned(rows, chains) and not diag_done:
                now = time.monotonic()
                idle_since = {g: idle_since.get(g, now) for g in free - compute_cards()}
                sustained = sorted((g for g in idle_since if now-idle_since[g]>=DIAGNOSTIC_IDLE_SECONDS),
                                   key=lambda g: (idle_since[g],g))
                target = diagnostic_target(rows, sustained)
                if target:
                    t,g = target
                    p = start(t,g)
                    if p is not None:
                        children[t]=(g,p)
                        idle_since.pop(g,None)
            else:
                idle_since.clear()
            time.sleep(8)
        except Exception:
            if test:raise
            idle_since.clear()
            record('dispatch','monitor_error',detail=traceback.format_exc())
            time.sleep(20)
if __name__=='__main__':
    if sys.argv[1]=='audit':monitor(True)
    elif sys.argv[1]=='diagnostics-only':
        with (Q/'diagnostic_policy.lock').open('a') as policy_lock:
            fcntl.flock(policy_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify()
            monitor(diagnostics_only=True)
    elif sys.argv[1]=='run':
        verify()
        locks=[]
        for name in ['dispatch_v2']+['worker'+str(i) for i in range(4)]+diag:
            f=(Q/(name+'.lock')).open('a')
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(f)
        (Q/'attempts').mkdir(exist_ok=True)
        record('dispatch','online',pid=os.getpid())
        monitor()
