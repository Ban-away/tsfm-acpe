from bound21 import *
from evaluate21 import consecutive
@torch.inference_mode()
def main(job):
 lock=guard('stress'+str(job))
 d=load();a=np.load(R/'trials.npz')['a'];a=a[a[:,2]==72];g=a[:,3]
 last=a[:,0]+a[:,1]-49
 j=np.c_[last-1,last].ravel()
 assert (d['grp'][j-48]==d['grp'][j]).all()
 ix=np.load(R/'simple.npz')['ix']
 weights=np.load(R/'Bweights.npz')
 tr=d['period']==0
 sd=d['Z'][tr].std(0)
 step=d['step']
 hist=d['h']
 unscaled=np.c_[d['z'],hist[:,-1]-d['Z'],hist[:,-1]-hist[:,-6],hist[:,-1]-hist[:,-31],np.ptp(hist,1)]
 u0=unscaled[tr].mean(0);us=unscaled[tr].std(0)
 b=Context(d,0);base=b.features.clone()
 net=net21(0)
 modelname=['bounded','strict'][job]
 models=[]
 for k in seeds:
  m=Controlled(modelname).cuda()
  ck=torch.load(R/f'B0_{modelname}_{k}.pt',map_location='cuda',weights_only=True)
  m.load_state_dict(ck['state']);models.append(m.eval())
 pick=j[::2];x=hist[pick].copy();x[:,:,1]+=.5
 state=encode(net,x-x[:,-1:],True)
 encdiff=(state-b.b[device(pick)]).abs().max().item()
 assert encdiff<2e-5
 check=[];rows=[]
 def evaluate(inlet):
  f=unscaled.copy();f[:,1]+=inlet/sd[1]
  b.features=device(np.clip((f-u0)/us,-6,6).astype('f'))
  b.q=torch.cat([b.features,b.q[:,15:]],1)
  # Current and all 48 prior windows share the constant inlet shift: pairwise physical distances cancel.
  return np.stack([m(b,device(j)).cpu().numpy() for m in models]).mean(0)
 w=evaluate(0)
 err=np.max(abs(w-weights[modelname][np.searchsorted(ix,j)]))
 assert err<1e-5
 prev=j[:,None]+np.arange(-48,0);x=d['err'];z=x[j]-(w*x[prev]).sum(1)
 limit=pd.read_csv(D/'Bbackground.csv').query("method==@modelname and budget=='one' and subset=='all'").threshold.iloc[0]
 def alarm(y):
  val=y.reshape(-1,2)
  return ((val>limit).all(1)).astype(int)-((val< -limit).all(1)).astype(int)
 quiet=alarm(z)==0
 for scenario,amp,amount in [('temperature',2,0),('single_probe',.25,0),('inlet_opposite',2,-.5),('inlet_same',2,.5),('inlet_only',0,.5)]:
  scores=[];signals=[]
  for sign in [-1,1]:
   w1=evaluate(amount*sign)
   v=sign*(amp-amount*d['B'][1]/sd[1])
   z1=x[j]+v-(w1*(x[prev]+v)).sum(1)
   scores.append(quiet&(alarm(z1)==sign if amp else alarm(z1)!=0));signals.append(sign*(z1-z).reshape(-1,2)[:,1])
  rows.append([modelname,scenario,len(g),len(set(g)),by(np.mean(signals,0),g).mean(),by(np.mean(scores,0),g).mean()])
 # Verify one-step update recurrence directly on the actual histories with an unknown onset.
 origin=j-step[j];allidx=j[:,None]+np.arange(-48,1)
 for onset in [0,6,12,18,24]:
  affected=np.arange(48)>=onset*2;v=2*(1-affected.mean())
  changed=d['r'][allidx]+2-(d['r'][origin[:,None]+np.arange(48)]+2*affected).mean(1,keepdims=True)
  delta=changed[:,-1]-(changed[:,:-1]*w).sum(1)-z
  verify=np.max(abs(delta-v*(1-w.astype(float).sum(1))))
  assert verify<2e-6
  check.append([modelname,onset,encdiff,err,verify,by(delta.reshape(-1,2)[:,1],g).mean()/2])
 write('stress'+str(job),rows,'model condition trials segments net_temperature confirmation')
 write('anchor'+str(job),check,'model onset_hour native_error replay_error shift_error retained')
 print('COMPLETE',modelname)
if __name__=='__main__':main(int(sys.argv[1]))
