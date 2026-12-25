import glob, json, os
import numpy as np
import pandas as pd
os.chdir('/root/autodl-tmp/gemini_exp_1225')
D = 'e5_tsfm_zoo'
print('=== HPTLPT random runs ===')
for bk in ['random_flowstate', 'random_tirex2', 'flowstate', 'tirex2']:
    fs = glob.glob(f'{D}/HPTLPT.{bk}__*.unit.csv')
    buds = sorted(set(f.split('__')[1].split('_s')[0] for f in fs))
    print(bk, 'HPTLPT n=', len(fs), 'budgets=', buds)
print('=== total random runs all fams ===')
for bk in ['random_flowstate', 'random_tirex2']:
    fs = glob.glob(f'{D}/*.{bk}__*.unit.csv')
    fams = sorted(set(f.split('/')[-1].split('.')[0] for f in fs))
    print(bk, 'n=', len(fs), 'fams=', fams)
print('=== total e5 unit csv ===', len(glob.glob(f'{D}/*_s*.unit.csv')))
print('=== HPTLPT cache dims ===')
for b in ['flowstate', 'random_flowstate', 'tirex2', 'random_tirex2']:
    p = f'cache/HPTLPT/{b}.tokens.npy'
    print(b, np.load(p, mmap_mode='r').shape if os.path.exists(p) else 'NO CACHE')
print('=== SHA256SUMS line count + covers random? ===')
lines = open(f'{D}/SHA256SUMS.txt').read().splitlines()
print('n_lines=', len(lines))
print('random_flowstate listed=', sum('random_flowstate' in l for l in lines))
print('random_tirex2 listed=', sum('random_tirex2' in l for l in lines))
print('HPTLPT listed=', sum('HPTLPT' in l for l in lines))
print('=== e5b summary ===')
print(json.dumps(json.load(open('e5b_summary.json')), indent=1, ensure_ascii=False)[:1500])
print('=== e5b holm csv rows + HPTLPT pretrain-better sig ===')
h = pd.read_csv(f'{D}/e5b_clean_pretrain_ablation_holm.csv')
print('rows=', len(h), 'fams=', sorted(h.family.unique()))
s = h[(h.sig) & (h.pretrain_better) & (h.metric == 'lateauc_p1')]
print('lateauc sig pretrain-better by backbone/family:')
print(s.groupby(['pretrained', 'family']).size().to_string())
print('HPTLPT lateauc sig pretrain-better cells:')
print(s[s.family == 'HPTLPT'][['pretrained', 'budget', 'mean_gain', 'p_holm', 'w', 'l']].to_string(index=False))