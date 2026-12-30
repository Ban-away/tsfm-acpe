"""Independent checks on aggregate CSVs. Run alongside S54 (no GPU or telemetry required)."""
from pathlib import Path
import csv,math,itertools
D=Path(__file__).resolve().parent
def read(name,n,base=D):
 with (base/(name+'.csv')).open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==n
 return rows
def close(a,b):assert abs(float(a)-float(b))<1e-8,(a,b)
def ok(row):return float(row['reduction'])>=.03 and float(row['hi'])<0
def validate():
 assert __debug__
 seeds=['42','123','789']
 sizes=[7,7,6,7];windows=[1964,3397,1702,1656]
 for z in read('splits',10):
  h=[int(q) for q in z['exclude'][4:]]
  assert int(z['overlap'])==0 and int(z['map_groups'])==28-7*len(h)
  assert int(z['held_groups'])==sum(sizes[i] for i in h)==27-int(z['train_groups'])
  assert int(z['held_windows'])==sum(windows[i] for i in h)==8719-int(z['train_windows'])
 for z in read('replay',12):
  assert float(z['checkpoint_error'])<.003
  if (z['outer'],z['seed'])!=('0','42'):assert float(z['retrain_difference'])<.003
 for z in read('fit',3):
  assert float(z['native_error'])<.003 and float(z['readout_error'])<1e-8
 for dev in [0,1]:
  for z in read('late'+str(dev),3):assert float(z['native_error'])<.003
 raw={}
 for z in read('validation',2304):
  o,v=int(z['outer']),int(z['valid'])
  assert o!=v and sizes[v]==int(z['segments'])
  k=o,v,z['seed'],int(z['epoch']),float(z['lr'])
  assert k not in raw;raw[k]=float(z['loss'])
 for o,z in enumerate(read('choices',5)):
  assert o==int(z['outer'])
  val=[v for v in range(4) if v!=o]
  def loss(e,r):
   return sum(sizes[v]*raw[o,v,seed,e,r] for v in val for seed in seeds)/(3*sum(sizes[v] for v in val))
  best=min((loss(e,r),e,r) for e in range(5,81,5) for r in [.0005,.002,.005])
  close(best[0],z['selected_loss']);close(loss(20,.002),z['reference_loss'])
  assert best[1:]==(int(z['epoch']),float(z['lr']))
 refdir=D.parent/'S54'
 if not refdir.is_dir():refdir=D.parent/'s54_codex'
 old={(r['clock'],r['condition'],r['control']):r for r in read('effects',252,refdir)}
 data={}
 for z in read('effects',480):
  key=tuple(z[t] for t in ['clock','condition','control','channel','comparison'])
  assert key not in data
  data[key]=z
  close(float(z['left'])-float(z['right']),z['delta'])
  close(1-float(z['left'])/float(z['right']),z['reduction'])
  assert float(z['lo'])<=float(z['hi'])
 checks=[]
 for tag,case in itertools.product(['original','other'],['first96','active480','all480','up480','down480','short480']):
  def new(k,ch='joint'):return data[tag,case,k,ch,'pre_vs_tuned']
  def diff(k,ch='joint'):return data[tag,case,k,ch,'tuned_vs_old']
  for k in ['tcn'+seed for seed in seeds]+['tcn_mean','tcn_ensemble']:
   ref=old[tag,case,k]
   close(ref['pretrained'],new(k)['left']);close(ref['baseline'],diff(k)['right'])
   assert new(k)['groups']==ref['groups'] and new(k)['windows']==ref['windows']
   for ch in ['speed','pressure','temp','joint']:
    close(new(k,ch)['right'],diff(k,ch)['left'])
   for col in ['left','right']:
    close(new(k)[col],sum(float(new(k,c)[col])/v for c,v in zip(['speed','pressure','temp'],[20,5,1]))/3)
  close(new('tcn_mean')['right'],sum(float(new('tcn'+s)['right']) for s in seeds)/3)
  if case in ('first96','active480'):
   orig=['common','history','last','tail']+[f+'_'+r for f in ['rand','tcn','gru'] for r in ['mean','ensemble']]
   assert all(ok(old[tag,case,k]) for k in orig+['history_tail','last_tail'])
   assert all(float(old[tag,case,f+s]['delta'])<0 for s in seeds for f in ['rand','tcn','gru'])
   sign=all(float(new('tcn'+s)['delta'])<0 for s in seeds)
   checks.append(sign and ok(new('tcn_mean')) and ok(new('tcn_ensemble')))
   print(tag,case,'mean/ensemble/sign',ok(new('tcn_mean')),ok(new('tcn_ensemble')),sign)
 print('All four conditions passed:',all(checks))
if __name__=='__main__':validate()
