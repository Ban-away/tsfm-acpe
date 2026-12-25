import numpy as np, json, os
from pathlib import Path
R = Path('/root/autodl-tmp')
m = np.load(R/'dyn_1360226/DS02.meta.npz')
print('dyn meta keys:', list(m.keys()))
a = np.load(R/'e8_1224/DS02.e8_42.npy'); o = np.load(R/'e8_1224/DS02.e8_42.orig.npy'); w = np.load(R/'e8_1224/DS02.e8_42.win.npy')
print('e8', a.shape, a.dtype, 'orig', o.shape, o.dtype, 'win', w.shape, w.dtype)
j = np.load(R/'joint_1224/DS02.both_42.npy'); print('joint both', j.shape, j.dtype)
c = np.load(R/'multichannel_1224/DS02.c2_42.npy'); print('c2', c.shape, c.dtype)
y = np.load(R/'e8_1224/DS02.Yseq.npy', mmap_mode='r'); print('Yseq', y.shape, y.dtype)
p = np.load(R/'gemini_exp_1225/prepared/DS02/meta.npz', allow_pickle=True)
print('prepared meta keys:', list(p.keys()))
print('prepared info shape', p['info'].shape, 'dyn info shape', m['info'].shape)
print('e8 config sample:')
cfg = json.load(open(R/'e8_1224/DS02.e8_42.config.json'))
print(json.dumps(cfg, indent=1)[:1500])
print('e8 sha256 sample:', json.load(open(R/'e8_1224/DS02.e8_42.sha256.json')))
for fam in ['DS02','DS04','HPC','HPTLPT']:
    mc = R/'multichannel_1224'
    have = {s: (mc/f'{fam}.{s}').exists() for s in ['F.npy','sensor_stats.npz','proxy.json']}
    print(fam, 'mc files', have)
    iv = R/'indep_validation_1224/residuals'
    print(fam, 'indep c2', [(iv/f'{fam}.c2_{s}.npy').exists() for s in [42,123,789]])
print('joint SHA256SUMS exists:', (R/'joint_1224/SHA256SUMS.txt').exists())
print('mc SHA256SUMS exists:', (R/'multichannel_1224/SHA256SUMS.txt').exists())
