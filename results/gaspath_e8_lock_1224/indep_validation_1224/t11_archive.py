"""t11 archival: verify c2+E8 residuals, collect to indep_validation_1224, SHA256, config.
Run after training completes. E8 weights stay in e8_1224 (referenced); c2 weights copied.
"""
import os, sys, json, hashlib, glob, shutil
import numpy as np
IV='/root/autodl-tmp/indep_validation_1224'; MC='/root/autodl-tmp/multichannel_1224'; E8='/root/autodl-tmp/e8_1224'; DYN='/root/autodl-tmp/dyn_1360226'
os.chdir(IV)
FAMS=['DS01','DS03','DS05','DS06','DS08a','DS08c','HPT','LPCHPC','ALL']; SEEDS=[42,123,789]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
inv=[]; sums=[]; failed=[]
os.makedirs(IV+'/residuals',exist_ok=True); os.makedirs(IV+'/weights_c2',exist_ok=True)
for f in FAMS:
 meta=np.load(DYN+'/'+f+'.meta.npz'); nev=len(meta['info'])
 for sch in ['c2','e8']:
  for s in SEEDS:
   src=(MC+f'/{f}.c2_{s}.npy') if sch=='c2' else (E8+f'/{f}.e8_{s}.npy')
   if not os.path.exists(src): failed.append(f'{f}.{sch}_{s}'); continue
   e=np.load(src)
   ok=(e.shape==(nev,5) and np.isfinite(e).all())
   if not ok: failed.append(f'{f}.{sch}_{s}(shape/finite)'); continue
   dst=IV+f'/residuals/{f}.{sch}_{s}.npy'; shutil.copy(src,dst)
   sums.append(f'{sha(dst)}  residuals/{f}.{sch}_{s}.npy')
   inv.append([f,sch,s,e.shape[0],e.shape[1],os.path.getsize(dst)])
   if sch=='c2':
    pt=MC+f'/{f}.c2_{s}.pt'
    if os.path.exists(pt): shutil.copy(pt,IV+f'/weights_c2/{f}.c2_{s}.pt'); sums.append(f'{sha(pt)}  weights_c2/{f}.c2_{s}.pt')
for p in sorted(glob.glob('indep_*.csv')+glob.glob('t11_eval.py')+glob.glob('PREREGISTRATION.md')+glob.glob('measures.py')):
 sums.append(f'{sha(p)}  {p}')
open('SHA256SUMS.txt','w').write('\n'.join(sums)+'\n')
pd=__import__('pandas')
pd.DataFrame(inv,columns='family scheme seed n_rows n_ch npy_bytes'.split()).to_csv('inventory.csv',index=False)
pd.DataFrame(failed,columns=['failed']).to_csv('failed_tasks.csv',index=False)
cfg={'task':'t11 independent validation 9 subsets','families':FAMS,'schemes':{'c2':'W4+X_s14 masked reconstruction (current)','e8':'Chronos-2 full finetune VAE+FiLM+decoder (original)'},
 'seeds':SEEDS,'unit_split':'dev sorted last->val rest->train; test partition->test (verified reproduces DS04.json exact)',
 'forbidden_inputs':'X_v14/T10 (t9); permissible W4+X_s14; target 5 responses',
 'protocol':'frozen measures.score P99 healthy-val + consecutive-3 same-flight + flight reset + 6000/100h + seed->unit equal weight',
 'c2_train':'8ep AdamW .003/.001 BS384 L1 clip1 1200val rng42; shared E1 4-cond Chronos cache',
 'e8_train':'8100 steps BS64 lr_enc1e-3/head5e-3 WD1e-3 cosine enc-clip1.0 final-epoch; recon score',
 'no_reverse_tuning':True,'scope':'application exploration / full characterization, NOT early-detection superiority claim',
 'n_failed':len(failed)}
json.dump(cfg,open('config_snapshot.json','w'),indent=2,ensure_ascii=False)
print('inventory rows',len(inv),'failed',failed)
print('ARCHIVE_DONE')