"""Compare a protected reference to re-centering every 96 seconds on the previous final block."""
from score46 import *
def level(r,update):
 segment=r.reshape(-1,5,6,3)
 y=segment.mean(2)
 if update:y[:,1:]-=segment[:,:-1,-1]
 return y
def main():
 lk=lock('carry');d=data();p=d['p'];g=d['g'];c=p==1
 rows=[];probe=[];shapes={}
 for shape,q in [('constant',np.ones(480)),('ramp',np.arange(1,481)/480)]:
  shapes[shape]=np.repeat(q.reshape(1,30,16,1).mean(2),3,axis=2)
  for update in (0,1):
   z=level(shapes[shape],update)[0,:,0]
   probe.append([shape,update,*z,z.mean()])
 for stage,key,r in loadres(d):
  if stage!='allfit':continue
  for update in (0,1):
   v=level(r,update)
   for select in ('mean','last'):
    summary=lambda s:s.mean(1) if select=='mean' else s[:,-1]
    u=summary(v)
    a,b=limit(u[c],g[c])
    F=(abs(u)/a>b).any(1);base=weights(g[c])@F[c];assert base<=.010001
    vals=[F]
    for shape,z in shapes.items():
     delta=summary(level(z,update))[0]*amp
     sign=[]
     for s in [-1,1]:
      inject=summary(level(r+s*z*amp,update))
      assert np.max(abs(inject-(u+s*delta)))<1.e-8
      sign.append(s*inject/a>b)
     vals.append(np.mean(sign,0)*~F[:,None])
    val=np.column_stack(vals)
    for phase,sub,idx in sets(d):
     if sub=='regular':continue
     rows.append([key,update,select,phase,sub,sum(idx),base,*weights(g[idx])@val[idx]])
 write('attenuation',probe,'shape update part1 part2 part3 part4 part5 average')
 write('carry',rows,'method update aggregation phase subset windows calibration bg N P T rampN rampP rampT')
 print('OK',len(rows))
if __name__=='__main__':main()
