import json, glob, os
import numpy as np
print('##### C2: D-shuf / D-const (fixed99) #####')
D = {42:0.9008, 123:0.8490, 456:0.8667, 789:0.8951, 2024:0.8998}
A = {42:0.8202, 123:0.8111, 456:0.7947, 789:0.8363, 2024:0.8210}
for tag, pat in [('D_shuf','e3_D_shuf_seed*_fixed99.json'), ('D_const','e3_D_const_seed*_fixed99.json')]:
    vals=[]
    for f in sorted(glob.glob('/root/autodl-tmp/logs_results/E3_工况处理四臂/'+pat)):
        d=json.load(open(f)); s=d['seed']; pf=d.get('primary_fixed')
        if not pf: print(f, 'NO primary_fixed'); continue
        c=pf['composite_5']; vals.append(c)
        print(f'{tag} s{s}: comp5={c:.4f} (D={D[s]:.4f}) diff={c-D[s]:+.4f} | A={A[s]:.4f} diffA={c-A[s]:+.4f}')
    if vals: print(f'  => {tag} mean={np.mean(vals):.4f} sd0={np.std(vals):.4f} n={len(vals)}')
print()
print('##### FD00x three-arm #####')
for ds in ['fd004','fd002']:
    for arm in ['A','B','D']:
        fs=sorted(glob.glob(f'/root/autodl-tmp/logs_results/fd00xarmed_{ds}_{arm}_s*.json'))
        if not fs: continue
        rows=[]
        for f in fs:
            d=json.load(open(f))
            p=d.get('primary') or {}
            rows.append((d.get('seed'), p.get('score'), p.get('f1'), p.get('auc'), p.get('fpr'), p.get('threshold')))
        sc=[r[1] for r in rows if r[1] is not None]
        print(ds, arm, 'n=%d'%len(sc), 'mean=%.4f'%np.mean(sc) if sc else '', 'sd=%.4f'%np.std(sc) if sc else '',
              [( r[0], None if r[1] is None else round(r[1],4)) for r in rows])
        if sc:
            print('    f1=%.4f auc=%.4f fpr=%.4f'%(np.mean([r[2] for r in rows]), np.mean([r[3] for r in rows]), np.mean([r[4] for r in rows])))
