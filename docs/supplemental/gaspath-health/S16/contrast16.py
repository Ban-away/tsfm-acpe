from base16 import *
from pair16 import increments
def measure(a,limit):
 mu=np.median(a[jc],0);sig=1.4826*np.median(abs(a[jc]-mu),0)
 strength=abs(triple((a-mu)/sig)).max(1);r=strength[jc]
 top=np.sort(r)[::-1]
 for k in range(int(len(jc)*limit),-1,-1):
  cut=top[k]
  if events(jc[r>cut])*1200<=len(jc)*1.5:break
 return mu,sig*cut,strength>cut
def run():
 lock16=guard('pair_eval')
 cd,cm,cw,ca=common()
 old=pd.read_csv(D/'replay.csv')
 bg=[];rows=[];stress=[];sep=[];rates={};comparisons=[]
 for k in ['none','pre']:
  with np.load(R/f'pair{k}.npz') as z:
   a=np.zeros((n,2,8));a[z['idx']]=z['bg']
   injected={(label,amp):z[label+str(amp)] for label in shapes for amp in [2,4]}
  for col,name in enumerate(['pair','adjusted']):
   for lim in [.001,.0025,.005]:
    mu,w,alarm=measure(a[:,col],lim);joint=ca|alarm
    assert alarm[jc].mean()<=lim and joint[jc].mean()<=.01 and events(jc[joint[jc]])*1200<=3*len(jc)
    for part,j in [('cal',jc),('late',jt)]:
     bg.append([k,name,lim,part,events(j[joint[j]])*1200/len(j),joint[j].mean(),alarm[j].mean(),by(alarm[j],s[j]).mean(),joint[ids].sum() if part=='late' else -1])
    for (label,amp),v in injected.items():
     vecs=increments() if label=='new' else vec
     r=inject(label,24);change=(r[:,-1]-r[:,0])[None,:,None]*vecs[:,None,:]
     commonflag=asflags((component(cd[ix][:,None]+change*amp)-cm)/cw)
     local=asflags((v[:,:,:,col,:]-mu)/w)
     flags=np.concatenate([commonflag,local],-1)
     clean=~joint[ids,None]
     exact=(flags[:,np.arange(18),ch]==sign)&((flags[:,:18]!=0).sum(2)==1)&clean
     rate=avg@exact
     for target,sl in [('single',slice(2,18)),('common',slice(0,2))]:
      u=rate[:,sl].mean(1)
      rates[k,name,lim,label,amp,target]=u
      rows.append([k,name,lim,label,amp,target,u.mean(),np.median(u),np.sum(u>0)])
      if name=='adjusted' and lim==.005:
       prev=old[(old.model==k)&(old.hours==24)&(old.method==name)&(old.path==label)&(old.amplitude==amp)&(old.target==target)]
       assert abs(prev.rate.item()-u.mean())<1.e-7
     if label=='new':
      for i in range(8):sep.append([k,name,lim,amp,i+1,*rate[:,2+2*i:4+2*i].mean(0)])
      for pair,sl in [('same',slice(18,74)),('opposite',slice(74,130))]:
       z=local[:,sl];true=vecs[sl]
       yes=(z==true).all(-1)&(commonflag[:,sl,0]==0)&clean
       wrong=((z!=0)&(z!=true)).any(-1)&clean
       some=((z==true)&(z!=0)).any(-1)&clean
       stress.append([k,name,lim,amp,pair,(avg@yes).mean(),(avg@some).mean(),(avg@wrong).mean()])
 for key,u in rates.items():
  k,name,lim,label,amp,t=key
  if k!='none' or t!='single':continue
  for kk,nn in [('pre',name),('none','adjusted')]:
   if (k,name)==(kk,nn):continue
   diff=u-rates[kk,nn,lim,label,amp,t]
   comparisons.append([name,lim,label,amp,kk,nn,diff.mean(),*ci(diff),(diff>1e-10).sum(),(diff< -1e-10).sum()])
 save('pair_background',bg,'model method limit period joint_per100 occupancy local local_run background')
 save('pair_replay',rows,'model method limit path amplitude target rate median_run runs_any')
 save('pair_probes',sep,'model method limit amplitude probe positive negative')
 save('two_probes',stress,'model method limit amplitude direction both_unique at_least_one spurious_local')
 save('pair_diff',comparisons,'method limit path amplitude other other_method diff lo hi wins losses')
 print('COMPLETE')
if __name__=='__main__':run()
