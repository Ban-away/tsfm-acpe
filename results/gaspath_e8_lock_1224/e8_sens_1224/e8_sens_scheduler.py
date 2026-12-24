"""E8 steelman sensitivity scheduler: 6 runs (DS04/DS02 x 3 seeds) on physical GPU 0-4 (all 5).
3x main-E8 budget (24300 steps). Independent dir e8_sens_1224; main E8 untouched.
threading.Lock + fresh-fd flock around queue-state RMW; per-tag .claim; verified-output skip.
"""
import os, sys, json, time, fcntl, subprocess, hashlib, threading, traceback
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
OUT = '/root/autodl-tmp/e8_sens_1224'; DATA = '/root/autodl-tmp/e8_1224'; PY = '/root/miniconda3/bin/python'
FAMS = ['DS04', 'DS02']; SEEDS = [42, 123, 789]; GPUS = [0, 1, 2, 3, 4]; STEP_BUDGET = 24300; BS = 64
os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
_inst = open('sens_scheduler.lock', 'a')
try: fcntl.flock(_inst, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError: print('sens scheduler already running'); sys.exit(0)
_tlock = threading.Lock()
def with_lock(fn):
    with _tlock:
        lk = open('sens_queue.lock', 'a'); fcntl.flock(lk, fcntl.LOCK_EX)
        try: return fn()
        finally: fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
def log(*s):
    msg = time.strftime('%F %T') + ' ' + ' '.join(map(str, s)); print(msg, flush=True)
    with open('sens_progress.log', 'a') as fd: fd.write(msg + '\n')
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
pc = json.load(open(DATA + '/precheck.json'))
def ep_for(f):
    spe = int(np.ceil(pc[f]['n_train'] / BS)); return int(np.ceil(STEP_BUDGET / spe)), spe
def verified(tag, f):
    rp = f'{OUT}/{tag}.npy'
    if not os.path.exists(rp): return False
    try:
        e = np.load(rp); n_ev = pc[f]['n_val'] + pc[f]['n_test']
        if e.shape != (n_ev, 5) or not np.isfinite(e).all(): return False
        sums = json.load(open(f'{OUT}/{tag}.sha256.json'))
        return all(sha_file(f'{OUT}/{name}') == h for name, h in sums.items())
    except Exception: return False
STATE = 'sens_queue_state.json'
def save(st): json.dump(st, open(STATE + '.tmp', 'w'), indent=1); os.replace(STATE + '.tmp', STATE)
def build():
    st = {'tasks': {}, 'step_budget': STEP_BUDGET, 'gpus': GPUS, 'created': time.strftime('%F %T')}
    for f in FAMS:
        ep, spe = ep_for(f)
        for s in SEEDS:
            tag = f'{f}.e8sens_{s}'
            st['tasks'][tag] = {'family': f, 'seed': s, 'ep': ep, 'steps_per_ep': spe,
                                'status': 'done_verified' if verified(tag, f) else 'pending',
                                'gpu': None, 'pid': None, 'cmd': None, 'start': None, 'end': None, 'exit': None}
    save(st); return st
def env_snapshot():
    import torch, platform
    st = os.statvfs('/root/autodl-tmp')
    env = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
           'gpus_used': GPUS, 'disk_free_gib': st.f_bavail * st.f_frsize / 1024**3,
           'host': platform.node(), 'time': time.strftime('%F %T'), 'step_budget': STEP_BUDGET}
    json.dump(env, open('sens_env_snapshot.json', 'w'), indent=2); log('ENV', json.dumps(env)); return env
env = env_snapshot()
if env['disk_free_gib'] < 8: log('ABORT disk < 8GiB'); sys.exit(1)
state = with_lock(build)
log('SENS_QUEUE', {t: v['status'] for t, v in state['tasks'].items()})
def pick(gpu):
    def _p():
        st = json.load(open(STATE))
        for tag, v in st['tasks'].items():
            if v['status'] == 'pending' and not os.path.exists(f'{OUT}/{tag}.claim') and not verified(tag, v['family']):
                v['status'] = 'assigned'; v['gpu'] = gpu; v['start'] = time.strftime('%F %T'); save(st); return tag, v
        return None
    return with_lock(_p)
def set_field(tag, **kw):
    def _f():
        st = json.load(open(STATE)); st['tasks'][tag].update(kw); save(st)
    with_lock(_f)
def finish(tag, rc):
    def _f():
        st = json.load(open(STATE)); v = st['tasks'][tag]
        v['end'] = time.strftime('%F %T'); v['exit'] = rc
        ok = (rc == 0) and verified(tag, v['family']); v['status'] = 'done' if ok else 'failed'; save(st); return ok
    return with_lock(_f)
def worker(gpu):
    while True:
        tag = None
        try:
            got = pick(gpu)
            if got is None: log(f'GPU{gpu} no pending, exit'); return
            tag, v = got; f, s, ep = v['family'], v['seed'], v['ep']
            cmd = [PY, '-u', 'e8_sens_train.py', '--family', f, '--seed', str(s), '--gpu', str(gpu), '--ep', str(ep)]
            envv = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
            os.makedirs('logs', exist_ok=True)
            with open(f'logs/{tag}.runlog', 'a') as lf:
                lf.write(time.strftime('%F %T') + ' CMD ' + ' '.join(cmd) + f' CUDA_VISIBLE_DEVICES={gpu}\n'); lf.flush()
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=envv, cwd=OUT)
                set_field(tag, pid=proc.pid, cmd=' '.join(cmd))
                log(f'GPU{gpu} START {tag} ep={ep} pid={proc.pid}')
                rc = proc.wait()
            ok = finish(tag, rc); log(f'GPU{gpu} END {tag} exit={rc} verified={ok}')
        except Exception:
            log(f'GPU{gpu} WORKER_ERROR', traceback.format_exc())
            if tag: finish(tag, -1)
            time.sleep(5)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(len(GPUS)) as pool: list(pool.map(worker, GPUS))
st = json.load(open(STATE))
failed = [t for t, v in st['tasks'].items() if v['status'] not in ('done', 'done_verified')]
with open('sens_failed_tasks.csv', 'w') as fd:
    fd.write('tag,family,seed,status,exit,start,end\n')
    for t in failed:
        v = st['tasks'][t]; fd.write(f"{t},{v['family']},{v['seed']},{v['status']},{v['exit']},{v['start']},{v['end']}\n")
if failed: log('SENS_COMPLETE_WITH_FAILURES', failed); sys.exit(1)
log('ALL_6_VERIFIED, running e8_sens_eval.py')
rc = subprocess.call([PY, '-u', 'e8_sens_eval.py'], cwd=OUT)
log('SENS_EVAL exit', rc); sys.exit(rc)
