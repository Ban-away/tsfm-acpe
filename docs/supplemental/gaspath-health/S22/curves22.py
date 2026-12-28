from base22 import *
def main():
 rows=[]
 ids,w,z,y,g,f=get(96)
 for fold,lab in enumerate(('fit','cal','late')):
  keep=f==fold
  a=z[keep,64:,:3]/tb.step.values[ids[keep],None,None]*200;s=g[keep]
  v=np.stack([np.median(a[s==j],0) for j in np.unique(s)])
  end=np.median(v[:,-5:],1)
  good=(end>0).all(1);ratio=v[good]/end[good,None]
  for j,label in enumerate(('speed','pressure','temperature')):
   quant=np.quantile(ratio[:,:,j],[.25,.5,.75],axis=0)
   for i in range(96):rows.append([lab,label,i,len(ratio),*quant[:,i]])
 write('relative',rows,'period output second segments q25 median q75')
if __name__=='__main__':main()
