import numpy as np, json, os
base = '/root/autodl-tmp/dyn_1360226'
for f in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    a = np.load(base + '/' + f + '.npz')
    print('===', f, 'npz keys:', list(a.keys()))
    for k in a.keys():
        print('  ', k, a[k].shape, a[k].dtype)
    m = np.load(base + '/' + f + '.meta.npz')
    print('  meta keys:', list(m.keys()))
    for k in m.keys():
        v = m[k]
        print('   meta', k, v.shape, v.dtype)
    u = a['info']
    print('  info col0 split counts:', np.bincount(u[:, 0].astype(int)))
    print('  info col1 units per split:', [sorted(np.unique(u[u[:, 0] == i, 1]).astype(int).tolist()) for i in range(3)])
    print('  healthy flags per split:', [np.unique(u[u[:, 0] == i, 3]).tolist() for i in range(3)])
    print('  info sample rows:', u[:3].tolist())
    print('  meta info sample:', m['info'][:2].tolist() if 'info' in m else None)
    if 'dyn' in m:
        print('  dyn unique:', np.unique(m['dyn']).tolist()[:10], 'mean', float(m['dyn'].mean()))
    if 'scale' in m:
        print('  scale:', m['scale'].tolist())
    if 'ym' in m:
        print('  ym:', m['ym'].tolist()); print('  sy:', m['sy'].tolist())
    if 'center' in m:
        print('  center:', m['center'].tolist()); print('  sd:', m['sd'].tolist())
    if 'beta' in m:
        print('  beta shape:', m['beta'].shape)
print('=== labels')
lab = json.load(open('/root/autodl-tmp/role_pilot_0040422/DS02.json'))
print('DS02 label entries:', len(lab), 'first:', lab[:3])
print('=== env check')
import torch, sys
print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ngpu', torch.cuda.device_count())
import chronos
print('chronos', getattr(chronos, '__version__', '?'), chronos.__file__)
