from common31 import *
from fit31 import ci,weight,solve
def train(d,block,style):
 p=d['period'];a=d['a'];b=d['b'];s=d['start'];e=d['end']
 i=a[p[b]==0];j=b[p[b]==0]
 w=weight(d['group'][j]);c=e[:-1][p[s[1:]]==0];t=s[1:][p[s[1:]]==0]
 if style=='joint':
  i=np.r_[i,c];j=np.r_[j,t];w=.5*np.r_[w,np.repeat(1/len(t),len(t))]
 assert np.all(p[j]==0) and np.all(p[i]==0)
 A=[]
 for h in block:
  v=h.astype(float)
  std=np.sqrt(w@np.sum((v[j]-v[i])**2,1))
  assert std>1.e-10
  A.append((v-np.average(v[i],axis=0,weights=w))/std)
 x=np.column_stack(A)/np.sqrt(len(A));y=d['y'][j]-d['y'][i]
 X=(x[j]-x[i])*np.sqrt(w)[:,None];b=y*np.sqrt(w)
 if X.shape[1]>len(X):coef=X.T@solve(X@X.T+.01*np.eye(len(X)),b,assume_a='pos')
 else:coef=solve(X.T@X+.01*np.eye(X.shape[1]),X.T@b,assume_a='pos')
 return x@coef
def bank(d,style):
 x=d['X']
 values={'previous':np.zeros(len(x))}
 for k in (3,5,13):
  a=x[:,:,:k]
  values['raw'+str(k)]=train(d,[a.mean(1)],style)
  values['stats'+str(k)]=train(d,[a.mean(1),a.std(1),a[:,-16:].mean(1)-a[:,:16].mean(1)],style)
 for name in ['load','mechanical','all','late','split','random1','random2','random3']:
  a=np.load(R/('sp_'+name+'.npz'))['features']
  values[name]=train(d,np.split(a,2,axis=1),style)
 values['random']=np.mean([values['random'+str(i)] for i in range(1,4)],0)
 return values
def main():
 h=lock('shortfit')
 d=dict(np.load(R/'short.npz'));p=d['period'];g=d['group']
 end=d['end'][:-1];start=d['start'][1:];j0=d['long'][1:]&d['long'][:-1]
 rows=[];contrast=[];stress=[]
 for style in ('within','joint'):
  values=bank(d,style);save('shortr_'+style,**values)
  for sample,i,j,ok in [('boundary',end,start,p[start]>0),('long',end,start,j0),('other',end,start,~j0),('stop',end,start,d['stop']),('uncertain',end,start,~d['stop']&d['missing']),('no_stop',end,start,~d['stop']&~d['missing']),('inside',d['a'],d['b'],p[d['b']]>0)]:
   for phase,k in [('cal',1),('post',2)]:
    pick=ok&(p[j]==k)
    if not sum(pick):continue
    ix=i[pick];jx=j[pick];gg=g[jx];result={}
    for key,v in values.items():
     x=d['y']-v
     r=x[jx]-x[ix];err=abs(r);z=by(err,gg);result[key]=z
     cal=p[start]==1;cut=abs(x[start[cal]]-x[end[cal]]).max()
     rows.append([style,sample,phase,key,len(err),len(z),z.mean(),np.median(err),np.mean(err>2),np.mean(err>4),np.mean(err>cut),cut])
    if phase=='post' and len(np.unique(gg))>=5:
     for ctrl in ('previous','raw3','raw5','raw13','stats13','all','late','mechanical','random','load'):
      delta=result['split']-result[ctrl]
      contrast.append([style,sample,ctrl,len(delta),sum(delta<0),delta.mean(),*ci(delta)])
 write('short_error',rows,'fit subset phase method pairs runs mae median_abs above2 above4 background cutoff')
 write('short_pair',contrast,'fit subset control runs better delta low high')
 print('COMPLETE shortfit')
if __name__=='__main__':main()
