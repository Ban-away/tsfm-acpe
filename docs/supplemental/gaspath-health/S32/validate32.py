from robust32 import *
def main():
 h=lock('validate')
 d,F=arrays();g=d['g'];p=d['p'];dp=d['dp'];y=d['y'];orig=np.load(R/'route.npz')
 u=dict(np.load(R/'secondary.npz'));g2=u['g'];dp2=u['dp'];y2=u['y']
 a=np.load(R/'confirm0.npz');r=np.load(R/'confirm1.npz')
 assert np.array_equal(a['base'],r['base'])
 B=np.c_[predictors(u)['power'],a['base']]
 A={'filter':B,'prior':np.c_[B,a['single']],'random':np.c_[B,r['single']],'shared':np.c_[B,a['shared']]}
 diff=[];tab=[];tests=[];result={}
 for k,x in A.items():
  train=np.r_[p==0,np.zeros(len(y2),bool)]
  Y=np.r_[y,y2];G=np.r_[g,g2];D0=np.r_[dp,dp2]
  pred=solve(np.vstack([F[k],x]),Y,G,D0,train,~train,.0001,.15,1.e6)
  err=abs(pred[:-len(y2)]-orig['fixed'+k][p>0]).max()
  assert err<1.e-7;tests.append([k,err])
  first=y-orig['fixed'+k]
  cut=np.quantile(abs(first[p==1]),.99,method='higher')
  result[k]=(first[p==2],y2-pred[-len(y2):],cut)
 for source,vec,groups in [(0,dp[p==2],g[p==2]),(1,dp2,g2)]:
  for name,ix in [('all',abs(vec)>=0),('moving',abs(vec)>=60),('quiet',abs(vec)<60),('up',vec>=60),('down',vec<=-60)]:
   gr=groups[ix];score={}
   for k,v in result.items():
    e=v[source][ix];cut=v[2];val=by(np.column_stack([abs(e),e,abs(e)>cut]),gr)
    tab.append([source,name,k,len(gr),len(val),cut,*val.mean(0)])
    score[k]=val
   for k,c in [('prior','filter'),('prior','random'),('shared','prior')]:
    for j,key in [(0,'mae'),(2,'background')]:
     d0=score[k][:,j]-score[c][:,j]
     diff.append([source,name,k,c,key,len(d0),sum(d0<0),d0.mean(),*ci(d0)])
 write('validation',tab,'sample subset method windows groups cut mae bias background')
 write('validation_pair',diff,'sample subset method control metric groups better delta low high')
 write('refit',tests,'method max_error')
 print('complete')
if __name__=='__main__':main()
