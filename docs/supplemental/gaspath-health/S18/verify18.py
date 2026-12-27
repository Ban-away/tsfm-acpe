from evaluate18 import *
def verify():
 lock=guard('verify')
 rows=[];names=set()
 for k in ['pre','shortOnly','rand1','rand2','rand3']:
  X,e=allpairs(k)
  for m in (list(cols) if k=='pre' else ['mech']):
   fun=predictor(k,m);v=X[ix.ravel()];out=fun(v);ind=[]
   for sd in seeds:
    name=f'{k}_{m}_{sd}';names.add(name)
    st=torch.load(R/(name+'.pt'),weights_only=True,map_location='cpu')
    a=((v-st['mid'])/st['scale']).clip(-12,12)
    d=st['net'];h=a[:,cols[m]]
    def layer(t,num):
     p=f'net.{num}.'
     z=t@d[p+'weight'].numpy().T+d[p+'bias'].numpy()
     return z if num==4 else z/(1+np.exp(-z))
    def net(t):return layer(layer(layer(np.c_[a[:,:3],t],0),2),4)
    if m=='linear':raw=h@d['net.weight'].numpy().T
    elif m=='free':raw=net(h)
    else:raw=.5*(net(h)-net(-h))
    ind.append(st['sy']*raw.ravel())
   err=np.max(abs(np.mean(ind,0)-out));assert err<1.e-4
   test=v.copy();test[:,3:]=0
   zero=np.max(abs(fun(test)))
   if m!='free':assert zero<1.e-7
   rows.append([k,m,len(seeds),len(v),err,zero])
  # Input-only paired features cannot carry any of the contemporaneous temperature signal.
  if k=='pre':
   before=pairs(k,288,ix.ravel())
   sel=q[ix.ravel()]
   old=y[sel].copy()
   try:
    y[sel,0]+=12
    after=pairs(k,288,ix.ravel())
   finally:y[sel]=old
   assert np.array_equal(before[0],after[0]) and np.any(abs(after[1]-before[1])>.9)
 assert len(names)==45 and names=={f.stem for f in R.glob('*.pt')}
 save('verification',rows,'encoder method seeds points max_abs_diff zero_input')
 print('COMPLETE',len(names))
if __name__=='__main__':verify()
