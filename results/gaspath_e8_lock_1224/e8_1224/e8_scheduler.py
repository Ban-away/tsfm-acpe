"""E8 5-GPU scheduler: one task per GPU at a time, .claim mutex, no duplicate starts.
Queue = 4 families x 3 seeds. EP per family = ceil(8100 / ceil(n_train/64)) to match the
original main config's optimizer-step budget (300ep x 27 batches = 8100 steps).
Before launch: skip tasks whose verified output already exists. Failures leave evidence
(FAILED.json / logs), never fabricated, no silent retry. After all 12 verified: run e8_eval.py.
Locking: threading.Lock (in-process) + fresh-fd fcntl.flock (cross-process) around every
queue-state read-modify-write; atomic tmp+rename writes.
"""
import os, sys, json, time, fcntl, subprocess, hashlib, threading, traceback
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

OUT = '/root/autodl-tmp/e8_1224'; PY = '/root/miniconda3/bin/python'
FAMS = ['HPC', 'HPTLPT', 'DS04', 'DS02']; SEEDS = [42, 123, 789]
NGPU = 5; STEP_BUDGET = 8100; BS = 64
os.chdir(OUT)

_inst = open('scheduler.lock', 'a')
try: fcntl.flock(_inst, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError: print('scheduler already running'); sys.exit(0)

_tlock = threading.Lock()
def with_lock(fn):
    with _tlock:
        lk = open('queue.lock', 'a')
        fcntl.flock(lk, fcntl.LOCK_EX)
        try: return fn()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN); lk.close()

def log(*s):
    msg = time.strftime('%F %T') + ' ' + ' '.join(str(x) for x in s)
    print(msg, flush=True)
    with open('progress.log', 'a') as fd: fd.write(msg + '\n')

def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

pc = json.load(open('precheck.json'))
def ep_for(f):
    spe = int(np.ceil(pc[f]['n_train'] / BS))
    return int(np.ceil(STEP_BUDGET / spe)), spe

def verified(tag, f):
    rp = f'{OUT}/{tag}.npy'
    if not os.path.exists(rp): return False
    try:
        e = np.load(rp)
        n_ev = pc[f]['n_val'] + pc[f]['n_test']
        if e.shape != (n_ev, 5) or not np.isfinite(e).all(): return False
        sums = json.load(open(f'{OUT}/{tag}.sha256.json'))
        for name, h in sums.items():
            if sha_file(f'{OUT}/{name}') != h: return False
        return True
    except Exception:
        return False

STATE = 'queue_state.json'
def save_state(st):
    json.dump(st, open(STATE + '.tmp', 'w'), indent=1); os.replace(STATE + '.tmp', STATE)

def build_queue():
    st = {'tasks': {}, 'step_budget': STEP_BUDGET, 'bs': BS, 'created': time.strftime('%F %T')}
    for f in FAMS:
        ep, spe = ep_for(f)
        for s in SEEDS:
            tag = f'{f}.e8_{s}'
            status = 'done_verified' if verified(tag, f) else 'pending'
            st['tasks'][tag] = {'family': f, 'seed': s, 'ep': ep, 'steps_per_ep': spe,
                                'status': status, 'gpu': None, 'pid': None,
                                'cmd': None, 'start': None, 'end': None, 'exit': None}
    save_state(st); return st

def env_snapshot():
    import torch, platform
    commit = subprocess.run(['git', '-C', '/root/autodl-tmp/code', 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    st = os.statvfs('/root/autodl-tmp')
    env = {'python': sys.version.split()[0], 'torch': torch.__version__,
           'cuda': torch.version.cuda, 'ngpu': torch.cuda.device_count(),
           'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           'code_commit': commit, 'disk_free_gib': st.f_bavail * st.f_frsize / 1024**3,
           'host': platform.node(), 'time': time.strftime('%F %T')}
    try:
        import chronos; env['chronos'] = getattr(chronos, '__version__', '?'); env['chronos_path'] = chronos.__file__
    except Exception: pass
    json.dump(env, open('env_snapshot.json', 'w'), indent=2)
    log('ENV', json.dumps(env)); return env

env = env_snapshot()
if env['disk_free_gib'] < 12:
    log('ABORT disk free < 12 GiB'); sys.exit(1)
state = with_lock(build_queue)
log('QUEUE', {t: v['status'] for t, v in state['tasks'].items()})

def pick(gpu):
    def _p():
        st = json.load(open(STATE))
        for tag, v in st['tasks'].items():
            if v['status'] == 'pending' and not os.path.exists(f'{OUT}/{tag}.claim') and not verified(tag, v['family']):
                v['status'] = 'assigned'; v['gpu'] = gpu; v['start'] = time.strftime('%F %T')
                save_state(st)
                return tag, v
        return None
    return with_lock(_p)

def set_field(tag, **kw):
    def _f():
        st = json.load(open(STATE)); st['tasks'][tag].update(kw); save_state(st)
    with_lock(_f)

def finish(tag, rc):
    def _f():
        st = json.load(open(STATE)); v = st['tasks'][tag]
        v['end'] = time.strftime('%F %T'); v['exit'] = rc
        ok = (rc == 0) and verified(tag, v['family'])
        v['status'] = 'done' if ok else 'failed'
        save_state(st); return ok
    return with_lock(_f)

def worker(gpu):
    while True:
        tag = None
        try:
            got = pick(gpu)
            if got is None:
                log(f'GPU{gpu} no pending tasks, worker exit'); return
            tag, v = got; f, s, ep = v['family'], v['seed'], v['ep']
            cmd = [PY, '-u', 'e8_train.py', '--family', f, '--seed', str(s), '--gpu', str(gpu), '--ep', str(ep)]
            envv = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
            os.makedirs('logs', exist_ok=True)
            with open(f'logs/{tag}.runlog', 'a') as lf:
                lf.write(time.strftime('%F %T') + ' CMD ' + ' '.join(cmd) + f' CUDA_VISIBLE_DEVICES={gpu}\n'); lf.flush()
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=envv, cwd=OUT)
                set_field(tag, pid=proc.pid, cmd=' '.join(cmd))
                log(f'GPU{gpu} START {tag} ep={ep} pid={proc.pid}')
                rc = proc.wait()
            ok = finish(tag, rc)
            log(f'GPU{gpu} END {tag} exit={rc} verified={ok}')
        except Exception:
            log(f'GPU{gpu} WORKER_ERROR', traceback.format_exc())
            if tag: finish(tag, -1)
            time.sleep(5)

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(NGPU) as pool:
    list(pool.map(worker, range(NGPU)))

st = json.load(open(STATE))
failed = [t for t, v in st['tasks'].items() if v['status'] not in ('done', 'done_verified')]
with open('failed_tasks.csv', 'w') as fd:
    fd.write('tag,family,seed,status,exit,start,end\n')
    for t in failed:
        v = st['tasks'][t]; fd.write(f"{t},{v['family']},{v['seed']},{v['status']},{v['exit']},{v['start']},{v['end']}\n")
if failed:
    log('SCHEDULER_COMPLETE_WITH_FAILURES', failed); sys.exit(1)
log('ALL_12_VERIFIED, running e8_eval.py')
rc = subprocess.call([PY, '-u', 'e8_eval.py'], cwd=OUT)
log('E8_EVAL exit', rc)
sys.exit(rc)
