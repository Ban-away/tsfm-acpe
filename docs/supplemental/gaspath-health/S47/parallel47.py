"""Optional inference-only job for seed 789, issued before the reader has completed seed 42."""
from learner47 import *
def main():
 lk=lock('predict789');assert_ready()
 key='tcn789'
 if (R/(key+'.npz')).exists():return
 assert not (R/'tcn42.npz').exists()
 assert all((R/(key+f'_fold{k}.pt')).exists() for k in range(5))
 d=sample('original');o=sample('other');fold=d['folds'];g=d['g']
 hist=d['x'][:,:320,1:]-d['driver'][:,:320];alt=o['x'][:,:320,1:]-o['driver'][:,:320]
 y=np.full((2,len(g),30,3),np.nan,'f');rows=[]
 for k in range(5):
  obj=torch.load(R/(key+f'_fold{k}.pt'),map_location='cpu',weights_only=True)
  assert obj['source']==sig(D/'learner47.py',D/'protocol.md')
  net=Two(TCN).cuda().eval();net.load_state_dict(obj['state'])
  j=np.flatnonzero(fold==k);t=np.flatnonzero((fold!=k)&(d['p']==0))
  assert not set(g[t])&set(g[j])
  y[:,j]=predict(net,hist[j])
  if k==4:y2=predict(net,alt)
  rows.append(['tcn',789,k,len(t),len(j),len(set(g[t])),len(set(g[j])),sum(a.numel() for a in net.parameters()),*obj['loss']])
  print('inference only',k,len(j),flush=True)
 assert np.isfinite(y).all() and np.isfinite(y2).all()
 assert not (R/'tcn123.npz').exists()
 save(key,original=y,other=y2)
 write(key,rows,'model seed fold train_windows predict_windows train_groups predict_groups parameters loss0 loss20')
 print('done')
if __name__=='__main__':main()
