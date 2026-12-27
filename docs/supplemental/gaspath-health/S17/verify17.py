from base17 import *
from train17 import Common,tasks,torch,inputs,emb,scaled
def run():
 lock=guard('verify')
 assert not set(s[fit])&set(s[cal|te]) and not set(s[cal])&set(s[te])
 assert tm[fit].max()<tm[cal].min() and tm[cal].max()<tm[te].min()
 assert len(set(tasks()))==36
 short,seq=inputs();h=scaled(short,fit);idx=np.linspace(0,len(ev)-1,97,dtype=int);u=ev[idx]
 reps={k:emb(i)[u] for i,k in enumerate(['pre','rand1','rand2','rand3'])}
 reps['raw']=scaled(seq,fit)[u];reps['shortOnly']=np.zeros_like(reps['pre'])
 rows=[];names=set()
 for k,sd,mode in tasks():
  name=f'{k}_{sd}_{mode}';ck=torch.load(R/(name+'.pt'),weights_only=True,map_location='cpu')
  net=Common(k);net.load_state_dict(ck['net']);net.eval()
  with torch.no_grad():v=net(torch.from_numpy(h[u]),torch.from_numpy(reps[k])).numpy()*ck['scale']
  with np.load(R/(name+'.npz')) as file:
   assert ck['sig']==file['sig'] and ck['job']==name and np.array_equal(file['idx'],ev)
   assert np.isfinite(file['pred']).all()
   ref=file['pred'][idx]
  assert np.allclose(v,ref,rtol=1.e-5,atol=.0002),name
  rows.append([k,sd,mode,len(u),*np.max(abs(v-ref),0)])
  names.add(name)
 assert names=={f.stem for f in R.glob('*.pt')}
 save('weights',rows,'model seed mode endpoints temperature_max speed_max pressure_max')
 print('COMPLETE',len(rows))
if __name__=='__main__':run()
