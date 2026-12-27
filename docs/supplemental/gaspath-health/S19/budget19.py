from review19 import *
def assess():
 lock=guard('budget')
 v,a,i,t,s,y=data(96);tr,C,T=[a[:,2]==k for k in range(3)];g=a[T,1]
 preds=dict(np.load(R/'pred96.npz'));preds.update(dict(np.load(R/'morepred96.npz')))
 out=[];rob=[]
 for k in ['pre_sync','pre_stage','pre_wrong','lowpass','long_pre_memory','r1_stage','r2_stage','r3_stage','base']:
  r=(y-preds[k]).reshape(len(a),-1);b=abs(confirm(r)).max(1)
  dirs=np.array([-1,1])[:,None,None]
  z=confirm(r[T][None]+2*dirs*np.arange(7,96,8)/96)
  def score(h):
   ok=abs(z)>h
   valid=ok.any(2)&(b[T]<=h)&((np.take_along_axis(z,ok.argmax(2)[...,None],axis=-1)*dirs).squeeze(2)>h)
   return group(valid.mean(0),g).mean()
  for q in [.01,.025,.05,.075,.10,.15]:
   cut=np.quantile(b[C],1-q,method='higher')
   out.append([q,k,cut,np.sum(b[C]>cut),np.sum(b[T]>cut),group(b[T]>cut,g).mean(),score(cut)])
  for u in np.unique(a[C,1]):
   cut=np.quantile(b[C&(a[:,1]!=u)],.95,method='higher')
   rob.append([k,cut,group(b[T]>cut,g).mean(),score(cut)])
 write('budget',out,'budget model halfwidth cal_count late_count background correct')
 f=pd.DataFrame(rob,columns=['model','cut','background','correct'])
 tab=f.groupby('model').agg(['min','median','max'])
 tab.columns=['_'.join(c) for c in tab.columns]
 tab.to_csv(D/'omit_calibration_segment.csv',float_format='%.9f')
 print('COMPLETE')
if __name__=='__main__':assess()
