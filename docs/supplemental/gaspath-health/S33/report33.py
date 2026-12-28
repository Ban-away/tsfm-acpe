from prepare33 import *
def main():
 h=lock('report')
 d=get();B,V,u,r=covars(d);u3=dict(np.load(R/'third.npz'))
 for k in ['x','y','g','dp']:d[k]=np.concatenate([d[k],u3[k]])
 p=np.r_[d['p'],np.full(len(u3['y']),4)];d['p']=p;g=d['g'];y=d['y'];dp=d['dp']
 origin=np.load(R/'outputs.npz')
 X=np.vstack([B,basis(u3['x'])[0]])
 def reg(x,z=y):return solve(x,z,g,dp,p==0,np.ones(len(y),bool),.0001,.15,1.e6)
 pred={'filter':reg(X)};pairs=[];checks=[];scores=[]
 for card,name,Y in [(0,'prior',u),(1,'random',r)]:
  c=np.load(R/f'thirdstate{card}.npz');a=np.load(R/f'reflect{card}.npz')
  feat={name:np.vstack([Y,c['Y']])}
  for k in ['readout','odd','quarter','wide','even']:feat[('r' if card else '')+k]=np.vstack([a[k],c[k]])
  for key,f in feat.items():
   pred[key]=reg(np.c_[X,f])
   pred[key+'_add']=pred['filter']+reg(f,y-pred['filter'])
   for tag in [key,key+'_add']:
    pairs.extend([(tag,v) for v in ['filter','prior','odd','readout'] if v!=tag])
  q=np.load(R/f'locked{card}.npz')
  for mode in (['rinside','routside'] if card else ['inside','sym','drive','outside','small']):
   for rate in [1,3]:
    key=mode+str(rate)
    shift=np.mean([q[key+'_'+str(i)].astype(float) for i in [42,123,789]],axis=0)
    base='filter' if mode=='small' else name
    pred[key]=np.r_[origin[key],pred[base][p==4]+shift]
    pairs.extend([(key,b) for b in ['prior','filter','sym'+str(rate),'outside'+str(rate),'rinside'+str(rate),'drive'+str(rate)] if b!=key])
 for key in ['filter','prior','random']:
  gap=abs(origin[key]-pred[key][p<4]).max()
  checks.append([key,gap]);assert gap<1.e-6
 for key in ['prior','random','odd','readout','inside1','sym1','rinside1','outside1','prior_add','odd_add']:
  for label,f in [('smooth',1/(1+(dp/60)**2)),('hard',1.*(abs(dp)<60))]:
   tag=key+'_'+label
   pred[tag]=pred['filter']+f*(pred[key]-pred['filter'])
   pairs.extend([(tag,b) for b in [key,'filter','prior','prior_smooth','random_smooth'] if tag!=b])
 assert np.isfinite(np.stack(list(pred.values()))).all()
 write('reconstruction',checks,'method max_difference')
 save('replay',**pred)
 evaluate(d,pred,pairs,'comparison')
 print('complete')
if __name__=='__main__':main()
