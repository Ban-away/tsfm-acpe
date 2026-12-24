import os, json, glob
import numpy as np
print('=== frozen_protocol.json locations ===')
for p in glob.glob('/root/autodl-tmp/**/frozen_protocol.json', recursive=True):
    print(' ', p)
for p in ['/root/autodl-tmp/joint_1224/frozen_protocol.json', '/root/autodl-tmp/e8_1224/frozen_protocol.json',
          '/root/autodl-tmp/frozen_protocol.json']:
    if os.path.exists(p):
        print('---', p); print(open(p).read()[:3000])
print('=== stage5_1224 files ===')
for f in sorted(glob.glob('/root/autodl-tmp/stage5_1224/*.py')): print(' ', os.path.basename(f))
print('=== joint_1224 training budget (joint.py) ===')
t = open('/root/autodl-tmp/joint_1224/joint.py').read()
for l in t.split('\n'):
    if 'range(' in l or 'split(' in l or 'AdamW' in l or 'lr=' in l or 'for ep' in l: print('  ', l.strip())
print('=== independent subset data availability ===')
NC = ['DS01', 'DS03', 'DS05', 'DS06', 'DS08a', 'DS08c']
AG = ['HPT', 'LPCHPC', 'ALL']
for f in NC:
    h5 = glob.glob('/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_' + f + '*.h5')
    lab = os.path.exists('/root/autodl-tmp/role_pilot_0040422/' + f + '.json')
    dyn = os.path.exists('/root/autodl-tmp/dyn_1360226/' + f + '.npz')
    print(f, 'h5', bool(h5), 'labels', lab, 'dyn_npz', dyn)
for f in AG:
    h5 = os.path.exists('/root/autodl-tmp/data/AGTF30/AGTF30_' + f + '.h5')
    lab = os.path.exists('/root/autodl-tmp/role_pilot_0040422/' + f + '.json')
    dyn = os.path.exists('/root/autodl-tmp/dyn_1360226/' + f + '.npz')
    print(f, 'h5', h5, 'labels', lab, 'dyn_npz', dyn)
print('=== role_pilot label files present ===')
print(sorted(os.path.basename(p) for p in glob.glob('/root/autodl-tmp/role_pilot_0040422/*.json')))
print('=== dyn npz present ===')
print(sorted(os.path.basename(p) for p in glob.glob('/root/autodl-tmp/dyn_1360226/*.npz') if not p.endswith('.meta.npz')))
