import glob, json, os
import numpy as np
import pandas as pd
os.chdir('/root/autodl-tmp/gemini_exp_1225')
print('=== e5 non-run files ===')
print([f for f in os.listdir('e5_tsfm_zoo') if '_s' not in f])
print('=== root e5b json ===')
if os.path.exists('e5b_summary.json'):
    print(json.dumps(json.load(open('e5b_summary.json')), indent=1, ensure_ascii=False)[:2500])
print('=== random_flowstate / random_tirex2 coverage ===')
for bk in ['random_flowstate', 'random_tirex2', 'flowstate', 'tirex2']:
    fs = glob.glob(f'e5_tsfm_zoo/*.{bk}__*.unit.csv')
    fams = sorted(set(f.split('/')[-1].split('.')[0] for f in fs))
    buds = sorted(set(f.split('__')[1].split('_s')[0] for f in fs))
    print(bk, 'n=', len(fs), 'fams=', fams, 'budgets=', buds)
print('=== cache dims HPC ===')
for b in ['flowstate', 'random_flowstate', 'tirex2', 'random_tirex2']:
    p = f'cache/HPC/{b}.tokens.npy'
    print(b, np.load(p, mmap_mode='r').shape if os.path.exists(p) else 'NO CACHE')
print('=== e5b holm csv search ===')
print(glob.glob('e5_tsfm_zoo/*holm*') + glob.glob('*e5b*') + glob.glob('e5_tsfm_zoo/*same*') + glob.glob('e5_tsfm_zoo/*clean*'))
print('=== e5_units kinds ===')
df = pd.read_csv('e5_tsfm_zoo/e5_units.csv', usecols=['family', 'method', 'seed'])
df['kind'] = df.method.str.split('__').str[0]
print(sorted(df.kind.unique()))
print('total unit rows', len(df))