from base16 import *
methods=['end','slope','adjusted']
def score(z,m,floor):
 if m=='end':return z[...,0,:]
 if m=='slope':return z[...,1,:]
 return z[...,1,:]/np.hypot(z[...,2,:],floor)
def evaluate():
 lock16=guard('evaluate')
 cd,cm,cw,ca=common()
 cs={}
 for label in shapes:
  r=inject(label,24);change=(r[:,-1]-r[:,0])[None,:,None]*vec[:,None,:]
  for amp in [2,4]:cs[label,amp]=asflags((component(cd[ix][:,None]+change*amp)-cm)/cw)
 hist=pd.read_csv('reports/s15_codex/dual_detection.csv')
 prior={'new':0.,'half':.5,'plateau':1.}
 back=[];out=[];probes=[];pair=[];rates={};rep=0
 for k in ['pre','none','shortOnly','raw','rand1','rand2','rand3']:
  with np.load(R/(k+'.npz')) as file:
   j=file['idx']
   assert np.array_equal(j,I[(cal|te)&(age>=minimum-2)])
   for h in [24,48]:
    z=np.zeros((n,3,8));z[j]=file['bg'+str(h)]
    floor=np.median(z[jc,2],0);assert floor.min()>0
    inj={(label,amp):file[f'{label}{h}_{amp}'] for label in shapes for amp in [2,4]}
    for m in methods:
     mu,w,alarm=norm(score(z,m,floor));bg=alarm|ca
     assert bg[jc].mean()<=.01 and events(jc[bg[jc]])*1200<=3*len(jc)
     for period,ix0 in [('cal',jc),('late',jt)]:
      cnt=events(ix0[bg[ix0]]);evloc=events(ix0[alarm[ix0]])
      back.append([k,h,m,period,cnt,cnt*1200/len(ix0),bg[ix0].mean(),ca[ix0].mean(),alarm[ix0].mean(),evloc*1200/len(ix0),by(bg[ix0],s[ix0]).mean(),np.median(w),np.median(floor)])
     for (label,amp),v in inj.items():
      local=asflags((score(v,m,floor)-mu)/w)
      flags=np.concatenate([cs[label,amp],local],-1)
      correct=(flags[:,np.arange(18),ch]==sign)&((flags!=0).sum(2)==1)&~bg[ids,None]
      rate=avg@correct
      for target,sl in [('common',slice(0,2)),('single',slice(2,18))]:
       rr=rate[:,sl].mean(1)
       rates[k,h,m,label,amp,target]=rr
       out.append([k,h,m,label,amp,target,rr.mean(),correct[:,sl].mean(),np.median(rr),(rr>0).sum(),bg[ids].sum(),(local[:,sl]!=0).any(2).mean()])
       if (k,h,m)==('pre',24,'end') and label in prior:
        old=hist[(hist.model=='pre')&(hist['mode']=='lag24')&(hist.prior==prior[label])&(hist.amplitude==amp)&(hist.target==target)]
        assert abs(old.rate.item()-rr.mean())<1.e-7 and old.background.item()==bg[ids].sum()
        rep+=1
      if k in ['pre','none','shortOnly']:
       for c in range(1,9):probes.append([k,h,m,label,amp,c,rate[:,c*2].mean(),rate[:,c*2+1].mean()])
  print('scored',k)
 for (k,h,m,label,amp,t),rr in rates.items():
  if k!='pre' or m!='adjusted' or t!='single':continue
  pairs=[('pre',h,'end'),('pre',h,'slope')]+[(a,h,m) for a in ['none','shortOnly','raw','rand1','rand2','rand3']]
  if h==24:pairs.append(('pre',48,m))
  for u,v,w in pairs:
   delta=rr-rates[u,v,w,label,amp,t]
   pair.append([h,label,amp,u,v,w,delta.mean(),*ci(delta),(delta>1e-10).sum(),(delta< -1e-10).sum()])
 assert rep==12
 save('background',back,'model hours method period events per100 occupancy common local local_per100 run_occupancy median_limit median_floor')
 save('replay',out,'model hours method path amplitude target rate pooled median_run runs_any background any_local_pooled')
 save('paired',pair,'hours path amplitude other other_hours other_method diff lo hi wins losses')
 save('probes',probes,'model hours method path amplitude probe positive negative')
 print('COMPLETE',rep)
if __name__=='__main__':evaluate()
