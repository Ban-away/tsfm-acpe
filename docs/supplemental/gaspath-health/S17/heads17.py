from base17 import *
def run():
 lock=guard('heads');rows=[];comp=[];reps=[];values={};errs={}
 v,u=drift_scores();m,w,alarm=calibration(v,.0025,.75)
 rates={}
 for k in ['pre','shortOnly','raw','rand1','rand2','rand3']:
  for mode in ['original','readout','mean','robust']:
   d=change(k,mode);mu,c,ca=criterion(d)
   if (k,mode)==('pre','original'):
    assert np.array_equal(ca,common()[3])
   joint=ca|alarm
   e=abs(component(d[jt]))[:,0]
   errs[k,mode]=by(e,s[jt])
   rv=[]
   for amp in [2,4]:
    inc=inject('new',24);shift=amp*(inc[:,-1]-inc[:,0])[None,:,None]*vec[:,None,:]
    cm=asflags((component(d[ix][:,None]+shift)-mu)/c)
    loc=asflags((u[amp]-m)/w)
    flags=np.concatenate([cm,loc],-1)
    ok=(flags[:,np.arange(18),ch]==sign)&((flags!=0).sum(2)==1)&~joint[ids,None]
    for label,sl in [('common',slice(0,2)),('single',slice(2,18))]:
     z=clean_group(ok[:,sl]);rv.append(z.mean());values[k,mode,amp,label]=z
   rows.append([k,mode,errs[k,mode].mean(),e.mean(),np.quantile(e,.95),c.item(),ca[jt].mean(),*splitmetrics(joint),*rv])
   if mode!='original':
    for sd in [42,123,789]:
     b=np.zeros((n,8));b[11:]=smooth(model(k,mode,[sd]))
     r=abs(component(b[jt]-b[jt-288]))[:,0]
     reps.append([k,mode,sd,by(r,s[jt]).mean(),r.mean()])
  print('evaluated',k)
 for mode in ['readout','mean','robust']:
  for kk,md in [('pre','original'),('pre','readout'),('pre','mean')]+[(a,mode) for a in ['shortOnly','raw','rand1','rand2','rand3']]:
   if (kk,md)==('pre',mode):continue
   for name in ['mae','common2','common4','single2','single4']:
    def value(k0,m0):return errs[k0,m0] if name=='mae' else values[k0,m0,int(name[-1]),name[:-1]]
    delta=value('pre',mode)-value(kk,md)
    comp.append([mode,kk,md,name,delta.mean(),*ci(delta),np.sum(delta>1e-8),np.sum(delta< -1e-8)])
 save('heads',rows,'model mode run_common_mae common_mae common_p95 threshold common_occ cal_per100 cal_occ joint_per100 joint_occ joint_run_occ common2 single2 common4 single4')
 save('head_seeds',reps,'model mode seed run_common_mae common_mae')
 save('head_pairs',comp,'pre_mode control control_mode metric diff lo hi positive negative')
 print('COMPLETE')
if __name__=='__main__':run()
