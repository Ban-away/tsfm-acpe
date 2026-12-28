from assess23 import *
def localridge(w,g,f,y,X):
 z=channels(w)[:,:64,3:]
 d=z.reshape(len(w),8,8,8).mean(2);trend=d[:,-1]-d[:,-2]
 p=w[:,:,1]
 x=(p[:,64:]-p[:,56:64].mean(1,keepdims=True)).reshape(len(w),-1,16).mean(2)
 u=[]
 for j in range(8):
  a=d[:,:,j]
  q=np.concatenate([a[:,-1:],a[:,:-1]-a[:,-1:]],1)
  feat=np.concatenate([X[0],np.repeat(q[:,None],x.shape[1],1),x[:,:,None]*q[:,None,[0,7]]],2)
  u.append(ridge(feat,y[:,:,3+j],g,f)[0])
 ans=np.stack(u,2)
 return ans-ans.mean(2,keepdims=True)
def main():
 guard=lock('scope_report');scores=[];pairs=[];pcheck=[]
 for h in (32,96):
  a,ix,w,g,f,y,X,p=samples(h)
  vals={j:p[j][:,:,3:] for j in ['physics','triple','power','local_zero','high','gated']}
  vals['probe_ridge']=localridge(w,g,f,y,X)
  for key in ['no_power','separate','alone','random1','random2','random3']:
   d=np.load(R/(key+'.npz'));j=np.searchsorted(d['idx'],ix)
   assert np.array_equal(d['idx'][j],ix)
   vals[key]=d['v'][j,:h//16,3:]
  vals['random_mean']=np.mean([vals['random'+str(k)] for k in (1,2,3)],0)
  prior=history(w)[:,0]==1
  for label,b in [('all',f==2),('prior',(f==2)&prior),('quiet',(f==2)&~prior),('cal',f==1),('new_time',(f==2)&~np.isin(a['t'][ix],tb.time.values.astype('datetime64[s]').astype(int)))]:
   errs={}
   for tag,v in vals.items():
    loss=abs(v[b]-y[b,:,3:])
    errs[tag]=meanby(loss.mean((1,2)),g[b])
    scores.append([h,label,tag,b.sum(),len(errs[tag]),errs[tag].mean()])
    if label=='all':
     for j,e in enumerate(meanby(loss.mean(1),g[b]).mean(0)):pcheck.append([h,tag,j+1,e])
   for name,base in [('triple',j) for j in vals if j!='triple']+[('separate','no_power'),('separate','alone')]:
    pairs.append([h,label,name,base,*ci(errs[name],errs[base])])
 write('scope',scores,'seconds group model events segments local')
 write('scope_pairs',pairs,'seconds group model baseline segments better estimate reference delta low high')
 write('scope_probes',pcheck,'seconds model probe local')
 print('COMPLETE')
if __name__=='__main__':main()
