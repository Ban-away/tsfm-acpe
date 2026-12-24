"""Independent-validation READ-ONLY readiness precheck (HOLD: no training/launch).
Checks the 9 independent subsets (task list §5) for h5 data, labels, dyn windows, and
reports readiness. Writes indep_precheck.json. Does NOT generate labels or run models.
"""
import os, json, glob
import numpy as np
NC = ['DS01', 'DS03', 'DS05', 'DS06', 'DS08a', 'DS08c']
AG = ['HPT', 'LPCHPC', 'ALL']
OUT = '/root/autodl-tmp/e8_1224'
rep = {'hold': True, 'lock_released': os.path.exists(OUT + '/LOCK_RELEASED'), 'subsets': {}}
for f in NC + AG:
    nc = f.startswith('DS')
    h5 = sorted(glob.glob('/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_' + f + '*.h5')) if nc \
        else (['/root/autodl-tmp/data/AGTF30/AGTF30_' + f + '.h5'] if os.path.exists('/root/autodl-tmp/data/AGTF30/AGTF30_' + f + '.h5') else [])
    lab = os.path.exists('/root/autodl-tmp/role_pilot_0040422/' + f + '.json')
    dyn = os.path.exists('/root/autodl-tmp/dyn_1360226/' + f + '.npz')
    yseq = os.path.exists(OUT + '/' + f + '.Yseq.npy')
    # h5 unit counts (read-only)
    units = {}
    if h5:
        import h5py
        with h5py.File(h5[0], 'r') as h:
            for sp in ['dev', 'test']:
                if 'A_' + sp in h:
                    units[sp] = sorted(np.unique(h['A_' + sp][:, 0]).astype(int).tolist())
    ready = bool(h5) and lab and dyn and yseq
    rep['subsets'][f] = {'kind': 'ncmapss' if nc else 'agtf30', 'h5': h5[0] if h5 else None,
                         'labels_present': lab, 'dyn_npz_present': dyn, 'Yseq_present': yseq,
                         'units': units, 'ready_to_launch': ready,
                         'prerequisites': ([] if lab else ['generate_labels(role_pilot json)']) +
                                          ([] if dyn else ['build_dyn_windows(prep.py logic)']) +
                                          ([] if yseq else ['regenerate_Yseq+meta+stats'])}
    print(f, 'h5', bool(h5), 'labels', lab, 'dyn', dyn, 'Yseq', yseq, 'ready', ready,
          'dev_units', len(units.get('dev', [])), 'test_units', len(units.get('test', [])))
json.dump(rep, open(OUT + '/indep_precheck.json', 'w'), indent=2)
n_ready = sum(v['ready_to_launch'] for v in rep['subsets'].values())
print('READY_TO_LAUNCH', n_ready, '/ 9 ; HOLD lock_released =', rep['lock_released'])
print('NOTE: all 9 lack labels/dyn/Yseq -> prerequisites gated behind unlock; no independent execution under HOLD.')
