"""Independent-validation launch framework — READY but HARD-GATED by HOLD (task list §4).
REFUSES to launch anything unless /root/autodl-tmp/e8_1224/LOCK_RELEASED exists (written only
after ALL §4 lock conditions are satisfied and the captain authorizes). Under HOLD this script
exits immediately without touching any independent subset.

Queue: 9 independent subsets (DS01/DS03/DS05/DS06/DS08a/DS08c + HPT/LPCHPC/ALL) x 2 schemes
  original = e8_train.py (Chronos-2+VAE+FiLM+decoder, reconstruction score; E8_PROTOCOL.md)
  current  = joint_1224 pipeline (cache.py -> feat.py chronos -> joint.py; head-only frozen
             Chronos features, 8ep BS384 — identical budget to E1/E2 external)
Per-subset data foundation produced by indep_prep.py (requires flight-level labels json).
5-GPU one-task-per-card, queue lock + per-tag .claim mutex, verified-output skip (no duplicates).
Single formal configuration; NO modification of model/inputs/thresholds from independent results.
"""
import os, sys, json, time, fcntl, subprocess, threading, hashlib
OUT = '/root/autodl-tmp/e8_1224'; PY = '/root/miniconda3/bin/python'
os.chdir(OUT)
# ===== HARD HOLD GATE =====
if not os.path.exists(OUT + '/LOCK_RELEASED'):
    print('HOLD: LOCK_RELEASED absent — independent validation NOT authorized (task list §4). Exiting without action.')
    sys.exit(0)
rel = json.load(open(OUT + '/LOCK_RELEASED'))
assert rel.get('all_lock_conditions_met') is True and rel.get('captain_authorized') is True, 'LOCK_RELEASED invalid'
print('LOCK_RELEASED verified:', rel)

NC = ['DS01', 'DS03', 'DS05', 'DS06', 'DS08a', 'DS08c']; AG = ['HPT', 'LPCHPC', 'ALL']
FAMS = NC + AG; SEEDS = [42, 123, 789]; NGPU = 5
JOINT = '/root/autodl-tmp/joint_1224'
_tlock = threading.Lock()
def with_lock(fn):
    with _tlock:
        lk = open('indep_queue.lock', 'a'); fcntl.flock(lk, fcntl.LOCK_EX)
        try: return fn()
        finally: fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
def log(*s):
    msg = time.strftime('%F %T') + ' ' + ' '.join(map(str, s)); print(msg, flush=True)
    with open('indep_progress.log', 'a') as fd: fd.write(msg + '\n')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

# tasks: (family, scheme, seed). original uses e8_train; current uses joint pipeline.
TASKS = [(f, sch, s) for f in FAMS for sch in ['original', 'current'] for s in SEEDS]
STATE = 'indep_queue_state.json'
def save(st): json.dump(st, open(STATE + '.tmp', 'w'), indent=1); os.replace(STATE + '.tmp', STATE)
def tag_of(f, sch, s): return f'{f}.{sch}_{s}'
def verified(tag):
    p = f'{OUT}/{tag}.npy'
    if not os.path.exists(p): return False
    try:
        e = np.load(p); return np.isfinite(e).all() and os.path.exists(f'{OUT}/{tag}.sha256.json')
    except Exception: return False
import numpy as np
def build():
    st = {'hold_released': True, 'tasks': {}}
    for f, sch, s in TASKS:
        tag = tag_of(f, sch, s)
        st['tasks'][tag] = {'family': f, 'scheme': sch, 'seed': s,
                            'status': 'done_verified' if verified(tag) else 'pending',
                            'gpu': None, 'pid': None}
    save(st); return st
st = with_lock(build)
log('INDEP_QUEUE', len(st['tasks']), 'tasks; ready', sum(v['status'] == 'done_verified' for v in st['tasks'].values()))

def prep_subset(f):
    # data foundation (labels prerequisite checked inside indep_prep.py)
    rc = subprocess.call([PY, '-u', 'indep_prep.py', f], cwd=OUT)
    if rc != 0: raise RuntimeError(f'prep failed {f} rc={rc}')

def run_task(f, sch, s, gpu):
    tag = tag_of(f, sch, s)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
    os.makedirs('indep_logs', exist_ok=True)
    if sch == 'original':
        # EP budget per E8_PROTOCOL (8100 steps); indep_prep writes precheck-like counts
        pc = json.load(open(f'{OUT}/{f}.indep_counts.json'))
        import math
        spe = math.ceil(pc['n_train'] / 64); ep = math.ceil(8100 / spe)
        cmd = [PY, '-u', 'e8_train.py', '--family', f, '--seed', str(s), '--gpu', str(gpu), '--ep', str(ep)]
    else:
        # current scheme: joint_1224 pipeline (cache->feat->joint), family-parameterized
        cmd = [PY, '-u', 'indep_joint.py', f, str(s), str(gpu)]
    with open(f'indep_logs/{tag}.runlog', 'a') as lf:
        lf.write(time.strftime('%F %T') + ' CMD ' + ' '.join(cmd) + '\n'); lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=OUT)
        def _pid():
            st = json.load(open(STATE)); st['tasks'][tag]['pid'] = p.pid; save(st)
        with_lock(_pid)
        log(f'GPU{gpu} START {tag} pid={p.pid}')
        rc = p.wait()
    def _fin():
        st = json.load(open(STATE)); v = st['tasks'][tag]
        v['status'] = 'done' if (rc == 0 and verified(tag)) else 'failed'; save(st)
    with_lock(_fin)
    log(f'GPU{gpu} END {tag} exit={rc}')

def worker(gpu):
    prepped = set()
    while True:
        def _pick():
            st = json.load(open(STATE))
            for tag, v in st['tasks'].items():
                if v['status'] == 'pending' and not os.path.exists(f'{OUT}/{tag}.claim'):
                    v['status'] = 'assigned'; v['gpu'] = gpu; save(st); return tag, v
            return None
        got = with_lock(_pick)
        if got is None: return
        tag, v = got; f, sch, s = v['family'], v['scheme'], v['seed']
        try:
            if f not in prepped:
                prep_subset(f); prepped.add(f)
            open(f'{OUT}/{tag}.claim', 'x').close()
            run_task(f, sch, s, gpu)
        except Exception as e:
            log(f'GPU{gpu} ERROR {tag}', repr(e))
            def _fail():
                st = json.load(open(STATE)); st['tasks'][tag]['status'] = 'failed'; save(st)
            with_lock(_fail)

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(NGPU) as pool: list(pool.map(worker, range(NGPU)))
st = json.load(open(STATE))
failed = [t for t, v in st['tasks'].items() if v['status'] not in ('done', 'done_verified')]
log('INDEP_COMPLETE failed=', failed)
sys.exit(1 if failed else 0)
