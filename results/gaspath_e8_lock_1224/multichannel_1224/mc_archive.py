"""t10 archival: verify artifacts, compute SHA256, write config/inventory/SHA256SUMS."""
import numpy as np, json, hashlib, os, glob
from pathlib import Path
import torch
D=Path('/root/autodl-tmp/multichannel_1224'); os.chdir(D)
FAMS=['DS02','DS04']; ARMS=['a','b','c','d']; SEEDS=[42,123,789]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
inv=[]; sums=[]
for f in FAMS:
 meta=np.load('../dyn_1360226/'+f+'.meta.npz'); nva=int((meta['info'][:,0]==1).sum());nte=int((meta['info'][:,0]==2).sum())
 for arm in ARMS:
  for sd in SEEDS:
   npy=f'{f}.{arm}_{sd}.npy'; pt=f'{f}.{arm}_{sd}.pt'
   e=np.load(npy); assert e.shape==(nva+nte,5) and np.isfinite(e).all(), npy
   w=torch.load(pt,map_location='cpu'); assert 'weights' in w and 'epoch' in w
   nparam=sum(v.numel() for v in w['weights'].values())
   inv.append([f,arm,sd,e.shape[0],e.shape[1],w['epoch'],round(float(w['val']),6),nparam,os.path.getsize(npy),os.path.getsize(pt)])
   for p in [npy,pt]:sums.append(f'{sha(p)}  {p}')
# sensor features/stats/proxy/precheck + metrics + scripts + logs
for p in sorted(glob.glob('*.F.npy')+glob.glob('*.S.npy')+glob.glob('*.sensor_stats.npz')+glob.glob('*.proxy.json')+glob.glob('precheck.json')+glob.glob('mc_*.csv')+glob.glob('*.py')+glob.glob('*.log')+glob.glob('*.sh')+glob.glob('frozen_protocol.json')):
 sums.append(f'{sha(p)}  {p}')
for f in FAMS:
 p=f+'.cache4'; sums.append(f'{sha(p)}  {p}')
Path('SHA256SUMS.txt').write_text('\n'.join(sums)+'\n')
pd_inv=__import__('pandas').DataFrame(inv,columns='family arm seed n_rows n_ch epoch val_l1 n_params npy_bytes pt_bytes'.split())
pd_inv.to_csv('inventory.csv',index=False)
cfg={'task':'t10 multichannel gaspath health baseline','families':FAMS,'arms':{
  'a':'both: 32 condition lag feats (reproduce E1 joint both)',
  'b':'both_sens: 32 + 23 non-response sensors x8 (frozen-compliant)',
  'c':'recon: 32 + 28 sensors x8, per-target mask response+proxy group, 5 outputs',
  'd':'both_topk: 32 + top-8 |partial_deg_given_hours| allowed non-response channels x8'},
 'topk':{'DS02':['P50','P2','P15','P21','W21','P24','P45','W22'],'DS04':['SmFan','W21','P21','P15','P50','P24','W25','W31']},
 'seeds':SEEDS,'protocol':{'epochs':8,'optimizer':'AdamW lr .003 wd .001','batch':384,'loss':'L1','clip':1.0,
   'val_select':'1200 healthy val windows rng42','backbone':'Chronos-2 first 11 layers fp16 (shared 4-cond cache)',
   'sensor_feats':'end + 7 lag diffs (lags 1/2/4/8/16/32/64), healthy-train normalized','target':'static residual / scale',
   'residual':'e=res-pred*scale (sy-normalized)','threshold':'healthy-val P99 higher','alarm':'consecutive-3 same-flight, flight-boundary reset',
   'fp_rate':'6000 points/100h','aggregation':'seed->unit equal weight (evaljoint mean)'},
 'proxy_groups':json.load(open('DS02.proxy.json')),
 'env':{'torch':torch.__version__,'gpus':'0/1/2/4 (2080Ti 22GB)','threads':'OMP/MKL/OPENBLAS=1'},
 'reproducibility_note':'arm a recomputation vs E1 both: residual meandiff~.002/maxdiff~.04 (GPU training non-determinism; E1 not deterministic). Eval verified: measures.score on E1 both residuals reproduces frozen fp100 1.1368/by10 .25/clean10 0 exactly.'}
json.dump(cfg,open('config_snapshot.json','w'),indent=2,ensure_ascii=False)
Path('failed_tasks.csv').write_text('task,reason\n')
print('inventory:');print(pd_inv.to_string(index=False))
print('SHA256 entries',len(sums));print('ARCHIVE_DONE')