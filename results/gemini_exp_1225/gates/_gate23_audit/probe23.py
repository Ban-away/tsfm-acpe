import numpy as np, glob, os
os.chdir('/root/autodl-tmp/gemini_exp_1225')
print('=== cache token dims HPTLPT ===')
for b in ['chronos2', 'random_chronos2', 'flowstate', 'tirex2', 'granite_ttm', 'sundial', 'moirai2', 'timesfm25', 'moment']:
    p = f'cache/HPTLPT/{b}.tokens.npy'
    if os.path.exists(p):
        print(b, np.load(p, mmap_mode='r').shape)
    else:
        print(b, 'NO CACHE')
print('=== e5 json files ===', glob.glob('e5_tsfm_zoo/*.json'))
print('=== e5 config anywhere ===', glob.glob('*e5*config*') + glob.glob('e5*/*.json'))
print('=== e3 pt count ===', len(glob.glob('e3_graph/*.pt')))
print('=== e5 pt count ===', len(glob.glob('e5_tsfm_zoo/*.pt')))
print('=== e5 unit csv count ===', len(glob.glob('e5_tsfm_zoo/*_s*.unit.csv')))
print('=== e6 units cols tail ===')
with open('e6_icl_transfer/e6_units.csv') as f:
    cols = f.readline().strip().split(',')
print(cols[-8:])
print('=== e6 units rows ===', sum(1 for _ in open('e6_icl_transfer/e6_units.csv')) - 1)
print('=== e5 method kinds ===')
import pandas as pd
df = pd.read_csv('e5_tsfm_zoo/e5_summary.csv')
print(sorted(df.method.str.split('__').str[0].unique()))
print('budgets:', sorted(df.method.str.split('__').str[1].unique()))
print('families:', sorted(df.family.unique()))