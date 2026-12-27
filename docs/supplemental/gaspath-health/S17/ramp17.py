from step17 import *
def ramp():
 lock=guard('ramp')
 slow,noise,fast=setup()
 comm={k:change('pre',k) for k in ['original','robust']}
 com={k:(d,criterion(d)) for k,d in comm.items()}
 vp=ids[:,None]+np.arange(-289,1)
 rise=np.maximum(0,1+(np.arange(-289,1)[:,None]+np.arange(-11,1))/288).mean(1)
 acts=np.maximum(0,1+(np.arange(-289,1)[:,None]+np.arange(-7,1))/288)
 b=hourly('none')
 base=np.concatenate([calculate(b[j[:,:,None]-np.arange(24,-1,-1)*12]) for j in np.array_split(vp,6)])
 def trend(z):return z[...,0,:]/np.hypot(z[...,1,:],noise)
 original={g:(flags(trend(base),p)!=0).any(-1) for g,p in slow.items()}
 bench=pd.read_csv('reports/s16_codex/timecourse.csv')
 rows=[];verified=0
 for amp in [2,4]:
  with np.load(S16/'path_none.npz') as f:v=f[f'v{amp}']
  S={g:flags(trend(v),p) for g,p in slow.items()}
  del v
  delta=amp*acts[:,:,None]*vec[2:,None,None,:]
  for mode in ['off','stable']:
   if mode=='stable':
    params,floor=fast[mode];f=[]
    for j in np.array_split(vp,20):
     u,r=differences(track(j)[:,None]+delta,mode)
     f.append(flags(u/np.sqrt(r+floor),params))
    F=np.concatenate(f)
   else:F=np.zeros_like(S['half'])
   for cm,(cd,cp) in com.items():
    c=flags(component(cd[vp][:,None]+amp*rise[:,None]*vec[2:,None,:]),cp)[...,0]
    for g,m in programs():
     if m!=mode:continue
     j=vp[:,2:];bg=original[g]|cp[2][j]
     if mode!='off':bg|=params[2][j]
     quiet=~bg.any(1)[:,None]
     pos=(S[g]>0)|(F>0);neg=(S[g]<0)|(F<0)
     active=pos.sum(-1)+neg.sum(-1)+(c!=0)
     match=np.take_along_axis(np.where(sign[None,2:,None,None]>0,pos,neg),(ch[2:]-1)[None,:,None,None],axis=-1)[...,0]&(active==1)
     start=(active>0).argmax(-1)
     good=quiet&np.take_along_axis(match,start[...,None],axis=-1)[...,0]
     wrong=quiet&(active>0).any(-1)&~good
     terminal=match[:,:,-1]&~bg[:,None,-1]
     if cm=='original' and mode=='off':
      lim=.005 if g=='full' else .0025
      prev=bench[(bench.model=='none')&(bench.limit==lim)&(bench.amplitude==amp)]
      assert abs(rate(good)-prev.first_clean.item())<1.e-7 and abs(rate(terminal)-prev.terminal.item())<1.e-7
      verified+=1
     rows.append([cm,g,m,amp,quiet.sum(),rate(quiet),rate(good),rate(wrong),rate(terminal),rate(good&(start<144)),rate(good&(start<216)),rate(quiet&match.any(-1))])
  print('evaluated',amp)
 assert verified==4
 save('ramp',rows,'common slope step amplitude quiet_trials quiet_rate first_clean wrong_first terminal first12 first18 any_correct')
 print('COMPLETE',verified)
if __name__=='__main__':ramp()
