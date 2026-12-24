import os, json, glob
import numpy as np
st = os.statvfs('/root/autodl-tmp')
print('disk_free_gib', round(st.f_bavail * st.f_frsize / 1024**3, 2))
for f in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    p = '/root/autodl-tmp/verify_4330039/' + f + '.range.npz'
    print(f, 'range.npz', os.path.exists(p), (list(np.load(p).keys()) if os.path.exists(p) else None))
    lp = '/root/autodl-tmp/role_pilot_0040422/' + f + '.json'
    print(f, 'labels', os.path.exists(lp))
# confirm measures import works from e8 cwd
import sys
sys.path.insert(0, '/root/autodl-tmp/joint_1224')
os.chdir('/root/autodl-tmp/e8_1224')
import measures
for f in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    parts = measures.data(f)
    u, va, te, dyn, y, secs = parts
    print(f, 'measures.data OK va', int(va.sum()), 'te', int(te.sum()), 'deg', int(y.sum()))
print('IMPORT_CHECK_PASS')
