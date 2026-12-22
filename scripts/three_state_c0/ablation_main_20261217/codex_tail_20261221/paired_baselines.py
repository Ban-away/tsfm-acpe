import os,csv,glob,collections,numpy as np,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
g=collections.defaultdict(dict)
for r in csv.DictReader(open('T11_delivery_prep/full_integration/t11_runs_long.csv',encoding='utf-8-sig')):
 if r['group'].startswith('T21_non') and 'DS' in r['tag'] or r['group'] in ('T19_multiseed','T19_unit_holdout'):
  k=next((x for x in r['tag'].split('_') if x.startswith('DS') or x in ['ALL','HPC','HPT','LPCHPC','HPTLPT']),None)
  g[k][r['arm'],r['seed']]=float(r['value']) if r['value'] else None

p=Path('codex_tail_20261221')
cnn={(r['dataset'],r['seed']):float(r['score']) for r in csv.DictReader(open(p/'audit_T34.csv'))}
base={(r['dataset'],r['method']):float(r['score']) for r in csv.DictReader(open(p/'audit_T35.csv'))}
assert len(cnn)==65 and len(base)==26
with open(p/'paired_baselines.csv','w',newline='') as h:
 w=csv.writer(h); w.writerow('dataset n full cnn pca ols delta wins std_delta'.split())
 for k in 'DS01 DS03 DS04 DS05 DS06 DS07 DS08a DS08c HPT HPC HPTLPT LPCHPC ALL'.split():
  f=g[k]
  a,b=np.array([[v,cnn[k,s]] for (m,s),v in f.items() if m=='full' and v]).T
  w.writerow([k,len(a),a.mean(),b.mean(),base[k,'pca'],base[k,'ols'],(a-b).mean(),sum(a>b),(a-b).std(ddof=1)])
  print(k,len(a),*(f'{v:.4f}' for v in (a.mean(),b.mean(),base[k,'pca'],base[k,'ols'],(a-b).mean())),sum(a>b))

