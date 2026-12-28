from fit32 import *
def main():
 h=lock('read')
 d=data();p=d['p'];g=d['g'];y=d['y'];pred=dict(np.load(R/'pred.npz'))
 z=np.load(R/'thermal0.npz');xr=np.load(R/'thermal1.npz')
 assert np.array_equal(z['origin'],xr['origin'])
 P=predictors(d)['power'];pairs=[];rows=[]
 for j,t in enumerate([4,8,16,32]):
  b=z['origin'][:,2*j+1];v=z['delta'][:,2*j+1]
  pred['forced'+str(t)]=b
  pred['native'+str(t)]=b+v
  pred['random'+str(t)]=b+xr['delta'][:,2*j+1]
  pairs.extend([('native'+str(t),k+str(t)) for k in ['forced','random']])
 x=d['x'][:,:64,3].astype(float)
 def run(key,X):
  v,j,loss=fit(X,y,g,p);pred[key]=v;rows.extend([[key,a,loss[i],int(i==j)] for i,a in enumerate(alphas)])
  pairs.extend([(key,c) for c in ['power','legacy']])
 base=z['origin'][:,2::2]
 run('native_free',np.c_[P,z['delta'][:,0]])
 run('filters',np.c_[P,base])
 run('enriched',np.c_[P,base,z['delta'][:,::2]])
 run('random_enriched',np.c_[P,base,xr['delta'][:,::2]])
 # Causal linear slopes over histories of 16,32,64 seconds.
 a=np.column_stack([x[:,-m:]@(np.arange(m)-(m-1)/2)/np.sum((np.arange(m)-(m-1)/2)**2) for m in [16,32,64]])
 run('history',np.c_[P,base,a])
 for c in ['filters','native_free','random_enriched','history']:pairs.append(('enriched',c))
 # S30 measured covariate and constant continuation, align by second.
 u=np.zeros((len(g),2));t=np.load(A/'aligned.npz')['t']
 for j in [0,1]:
  f=np.load('runs/s30_codex/second'+str(j)+'.npz')
  assert np.array_equal(f['t'],t[j::2]);u[j::2]=f['p']
 run('base_group',np.c_[P,base,u])
 run('combined',np.c_[P,base,u,z['delta'][:,::2]])
 pairs.extend([('combined',c) for c in ['base_group','enriched','history']])
 write('read_grid',rows,'method penalty validation chosen')
 save('pred2',**pred)
 evaluate(d,pred,pairs,'memory')
 print('complete')
if __name__=='__main__':main()
