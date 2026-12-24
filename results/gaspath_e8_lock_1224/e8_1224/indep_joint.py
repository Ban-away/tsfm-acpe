"""Current-scheme (joint model) runner for an independent subset — HOLD-gated wrapper.
Reuses the family-parameterized joint_1224 pipeline: cache.py (Chronos-2 hidden cache) ->
feat.py chronos (PCA features) -> joint.py (head-only, 8ep BS384, modes base/q/c/both x 3 seeds).
The current scheme = 'both' arm (condition-query + constant-history joint). After the pipeline,
aliases {f}.both_{seed}.npy -> {f}.current_{seed}.npy (+sha256) for the queue's per-seed tag.
PREREQUISITES (at unlock): dyn npz/meta/order accessible to joint_1224 (../dyn_1360226,
../verify_4330039 order), Chronos-2 model present. See INDEP_READY.md.
Usage: indep_joint.py FAMILY SEED GPU
"""
import os, sys, json, subprocess, hashlib, shutil
OUT = '/root/autodl-tmp/e8_1224'; JOINT = '/root/autodl-tmp/joint_1224'; PY = '/root/miniconda3/bin/python'
if not os.path.exists(OUT + '/LOCK_RELEASED'):
    print('HOLD: LOCK_RELEASED absent — indep_joint refuses to run.'); sys.exit(0)
f, seed, gpu = sys.argv[1], sys.argv[2], sys.argv[3]
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
def run(script, *args):
    rc = subprocess.call([PY, '-u', script, *args], cwd=JOINT, env=env)
    if rc != 0: raise RuntimeError(f'{script} {args} rc={rc}')
# cache + features + joint training (joint.py loops seeds/modes internally for family f)
run('cache.py', f)
run('feat.py', 'chronos', f)
run('joint.py', f)
src = f'{JOINT}/{f}.both_{seed}.npy'; dst = f'{OUT}/{f}.current_{seed}.npy'
if not os.path.exists(src): raise RuntimeError(f'missing joint output {src}')
shutil.copy(src, dst)
h = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
json.dump({os.path.basename(dst): h}, open(f'{OUT}/{f}.current_{seed}.sha256.json', 'w'))
print(f, 'current', seed, 'OK ->', dst)
