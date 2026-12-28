from fit32 import *
def main():
 h=lock('gain');d=data();p=d['p'];g=d['g'];y=d['y']
 x=np.load(A/'aligned.npz')['w'];u=x[:,56:64].mean(1)
 assert np.allclose(inputs(x)[0],d['x'],atol=1.e-5)
 temp=(u[:,6]-20)/10;pr=(u[:,7]-100)/5;P=(u[:,1]-4000)/1000
 N=u[:,4]/np.sqrt((u[:,6]+273.15)/288.15)
 c=np.column_stack([P,temp,pr]);z=np.column_stack([N,u[:,5]])
 t=np.load(R/'thermal0.npz');r=np.load(R/'thermal1.npz')
 f=t['origin'][:,2::2];a=t['delta'][:,::2];b=r['delta'][:,::2]
 e=np.c_[predictors(d)['power'],f]
 delta=d['x'][:,-16:,0].mean(1)
 m=np.c_[delta,f[:,1],f[:,3],abs(delta)]
 def blocks(a,b):return (a[:,:,None]*b[:,None,:]).reshape(len(g),-1)
 conditions=np.c_[e,blocks(m,c),abs(f),abs(delta)]
 aux=(x[:,64:,2:4]-u[:,None,2:4]).reshape(len(g),12,8,2).mean(2).reshape(len(g),24)
 sets={'point':conditions,'load':np.c_[e,blocks(m,c[:,:1]),abs(f),abs(delta)],'mechanical':np.c_[conditions,blocks(m,z)],'feedback':np.c_[conditions,aux]}
 pred=dict(np.load(R/'pred3.npz'));pairs=[];rows=[]
 for label,w in sets.items():
  assert np.isfinite(w).all()
  for tag,k in [('base',w),('pre',np.c_[w,a]),('random',np.c_[w,b])]:
   key=label+'_'+tag
   v,i,loss=fit(k,y,g,p);pred[key]=v;rows.extend([[key,d0,loss[j],int(j==i)] for j,d0 in enumerate(alphas)])
  pairs.extend([(label+'_pre',c) for c in [label+'_base',label+'_random','legacy','enriched','filters']])
 save('gain',**pred)
 write('gain_grid',rows,'method penalty validation chosen')
 evaluate(d,pred,pairs,'gain')
 print('complete')
if __name__=='__main__':main()
