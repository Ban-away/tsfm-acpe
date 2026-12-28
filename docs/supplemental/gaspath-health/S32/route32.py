from robust32 import *
def main():
 h=lock('route');d,F=arrays();g=d['g'];p=d['p'];dp=d['dp'];y=d['y']
 pred=dict(np.load(R/'reweight.npz'));pairs=[];rows=[]
 for j in [0,1]:
  v=np.load(R/f'random{j}.npz')['delta']
  F['random'+str(j+2)]=np.c_[F['filter'],v]
  z,i,loss=fit(F['random'+str(j+2)],y,g,p)
  pred['rand'+str(j+2)]=z
  rows.extend([[j+2,a,loss[k],int(i==k)] for k,a in enumerate(alphas)])
 for name,x in F.items():
  if name.startswith('point'):continue
  if name in ['filter','random']:pred['fixed'+name]=pred['rob_'+name];continue
  v=np.zeros(len(y));v[p>0]=solve(x,y,g,dp,p==0,p>0,.0001,.15,1.e6)
  pred['fixed'+name]=v
  pairs.append(('fixed'+name,'rob_filter'))
 pred['randavg']=np.mean([pred[k] for k in ['random_enriched','rand2','rand3']],0)
 for t in (40,60,80,120):
  tag='route'+str(t)
  for m in ['enriched','shared','filters','history','random_enriched','rand2','rand3','randavg','native_free']:
   pred[tag+m]=np.where(abs(dp)>=t,pred['rob_filter'],pred[m])
  pairs.extend([(tag+'enriched',k) for k in ['legacy','rob_filter','enriched',*[tag+m for m in ['filters','history','random_enriched','rand2','rand3','randavg','shared','native_free']]]])
 save('route',**pred)
 write('random_grid',rows,'trial penalty validation chosen')
 evaluate(d,pred,pairs,'route')
 print('complete')
if __name__=='__main__':main()
