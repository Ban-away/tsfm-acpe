import numpy as np, os, glob
OUT = '/root/autodl-tmp/e8_1224'
print('=== dir listing ===')
for f in sorted(glob.glob(OUT + '/*')):
    print(' ', os.path.basename(f), os.path.getsize(f))
print('=== stats shapes ===')
for f in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    p = OUT + '/' + f + '.e8stats.npz'
    if os.path.exists(p):
        st = np.load(p)
        print(f, {k: st[k].shape for k in ['mx', 'sx', 'mw', 'sw']}, 'hash', str(st['stats_sha256'])[:16])
    else:
        print(f, 'NO STATS')
print('=== precheck.json present ===', os.path.exists(OUT + '/precheck.json'))
if os.path.exists(OUT + '/precheck.json'):
    import json
    pc = json.load(open(OUT + '/precheck.json'))
    for f, v in pc.items():
        print(f, 'mx_len', len(v['mx']), 'sx_len', len(v['sx']), 'ntrain', v['n_train'])
