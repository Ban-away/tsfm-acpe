"""Gas-path feature audit scheduler: 14 subsets on 4 GPUs (0/1/2/4; GPU3 reserved for t5).
Dynamic queue, one subset per GPU at a time, .claim mutex, verified-output skip. threading.Lock +
fresh-fd flock. After all 14 done -> gaspath_aggregate.py builds channel_features.csv /
channel_combinations.csv / top ranking / SHA256SUMS.
"""
import os, sys, json, time, fcntl, subprocess, hashlib, threading, traceback
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
OUT = '/root/autodl-tmp/gaspath_audit_features'; PY = '/root/miniconda3/bin/python'
SUBSETS = ['DS02', 'DS04', 'HPC', 'HPTLPT', 'DS01', 'DS03', 'DS05', 'DS06', 'DS07', 'DS08a', 'DS08c', 'HPT', 'LPCHPC', 'ALL']
GPUS = [0, 1, 2, 4]
os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
_inst = open('gaspath_scheduler.lock', 'a')
try: fcntl.flock(_inst, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError: print('gaspath scheduler already running'); sys.exit(0)
_tlock = threading.Lock()
def with_lock(fn):
    with _tlock:
        lk = open('gaspath_queue.lock', 'a'); fcntl.flock(lk, fcntl.LOCK_EX)
        try: return fn()
        finally: fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
def log(*s):
    msg = time.strftime('%F %T') + ' ' + ' '.join(map(str, s)); print(msg, flush=True)
    with open('gaspath_progress.log', 'a') as fd: fd.write(msg + '\n')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def verified(f):
    return os.path.exists(f'{OUT}/{f}.channel_features.csv') and os.path.exists(f'{OUT}/{f}.channel_combinations.csv') \
        and os.path.exists(f'{OUT}/{f}.meta.json')
STATE = 'gaspath_queue_state.json'
def save(st): json.dump(st, open(STATE + '.tmp', 'w'), indent=1); os.replace(STATE + '.tmp', STATE)
def build():
    st = {'gpus': GPUS, 'tasks': {}}
    for f in SUBSETS:
        st['tasks'][f] = {'status': 'done_verified' if verified(f) else 'pending', 'gpu': None, 'pid': None}
    save(st); return st
import torch
env = {'python': sys.version.split()[0], 'torch': torch.__version__, 'gpus': GPUS,
       'disk_free_gib': os.statvfs('/root/autodl-tmp').f_bavail * os.statvfs('/root/autodl-tmp').f_frsize / 1024**3,
       'time': time.strftime('%F %T')}
json.dump(env, open('gaspath_env_snapshot.json', 'w'), indent=2); log('ENV', json.dumps(env))
state = with_lock(build); log('QUEUE', {f: v['status'] for f, v in state['tasks'].items()})
def pick(gpu):
    def _p():
        st = json.load(open(STATE))
        for f, v in st['tasks'].items():
            if v['status'] == 'pending' and not os.path.exists(f'{OUT}/{f}.claim') and not verified(f):
                v['status'] = 'assigned'; v['gpu'] = gpu; save(st); return f
        return None
    return with_lock(_p)
def finish(f, gpu, rc):
    def _fin():
        st = json.load(open(STATE)); v = st['tasks'][f]
        v['status'] = 'done' if (rc == 0 and verified(f)) else 'failed'; v['exit'] = rc; save(st)
    with_lock(_fin)
def worker(gpu):
    while True:
        f = None
        try:
            f = pick(gpu)
            if f is None: log(f'GPU{gpu} no pending, exit'); return
            try: open(f'{OUT}/{f}.claim', 'x').close()
            except FileExistsError:
                log(f'GPU{gpu} {f} claim exists, skip'); finish(f, gpu, 0); continue
            cmd = [PY, '-u', 'gaspath_features.py', f, str(gpu)]
            envv = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            os.makedirs('logs', exist_ok=True)
            with open(f'logs/{f}.runlog', 'a') as lf:
                lf.write(time.strftime('%F %T') + ' CMD ' + ' '.join(cmd) + '\n'); lf.flush()
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=envv, cwd=OUT)
                def _pid():
                    st = json.load(open(STATE)); st['tasks'][f]['pid'] = p.pid; save(st)
                with_lock(_pid)
                log(f'GPU{gpu} START {f} pid={p.pid}')
                rc = p.wait()
            finish(f, gpu, rc); log(f'GPU{gpu} END {f} exit={rc}')
        except Exception:
            log(f'GPU{gpu} ERROR', traceback.format_exc())
            if f: finish(f, gpu, -1)
            time.sleep(3)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(len(GPUS)) as pool: list(pool.map(worker, GPUS))
st = json.load(open(STATE))
failed = [f for f, v in st['tasks'].items() if v['status'] not in ('done', 'done_verified')]
with open('gaspath_failed_tasks.csv', 'w') as fd:
    fd.write('subset,status,exit\n')
    for f in failed: fd.write(f"{f},{st['tasks'][f]['status']},{st['tasks'][f].get('exit')}\n")
if failed: log('COMPLETE_WITH_FAILURES', failed); sys.exit(1)
log('ALL_14_DONE, aggregating')
rc = subprocess.call([PY, '-u', 'gaspath_aggregate.py'], cwd=OUT)
log('AGGREGATE exit', rc); sys.exit(rc)
