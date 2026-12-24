import os, glob, hashlib
os.chdir('/root/autodl-tmp/e8_1224')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
skip = {'SHA256SUMS.txt', 'queue.lock', 'scheduler.lock', 'indep_queue.lock'}
arts = sorted(f for f in os.listdir('.') if os.path.isfile(f) and f not in skip)
with open('SHA256SUMS.txt', 'w') as fd:
    for a in arts: fd.write(sha(a) + '  ' + a + '\n')
print('SHA256SUMS.txt regenerated entries', len(arts))
# self-verify a sample
import random
sample = random.sample(arts, min(6, len(arts)))
for a in sample:
    line = [l for l in open('SHA256SUMS.txt') if l.rstrip().endswith('  ' + a)][0]
    assert line.split('  ')[0] == sha(a)
print('SAMPLE_VERIFY_OK', sample)
