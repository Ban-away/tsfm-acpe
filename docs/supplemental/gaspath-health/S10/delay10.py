from review10 import *
rows=[]
for h in (32,96):
 ids,ss,g,(tr,ca,te),Y,P,H=align(h)
 saved=np.load(R/f'continuation{h}.npz')
 cmd=tb.step.values[ids]
 # Use the fit-period change in mean exhaust temperature over 4 or 8 seconds.
 # Align signs and aggregate first over events in a run, then over runs.
 for lag in (4,8):
  perturb=raw[ids[:,None],256+np.maximum(ss-lag,0)[None,:],9]-raw[ids[:,None],256+ss[None,:],9]
  kernel=meanby(perturb[tr]*200/cmd[tr,None],g[tr]).mean(0)
  for model in ['phys','combined','combined_history_0','combined_uni0','combined_group0','combined_decay']:
   residual=Y[:,:,2]-saved[model][:,:,2]
   # Segment-weighted absolute-deviation scale on the original calibration observations only.
   scale=meanby(abs(residual[ca]),g[ca]).mean(0).clip(.05)
   for method in ['max','scaled','projection','early']:
    def score(e):
     if method=='max':return abs(e).max(1)
     if method=='scaled':return abs(e/scale).max(1)
     if method=='early':return abs(e[:,ss<=32]).max(1)
     k=kernel/scale
     return np.sign(cmd)*((e/scale)@k)/np.linalg.norm(k)
    base=score(residual)
    th=crit(base[ca],g[ca])
    assert np.isfinite(th)
    cuts=[crit(base[ca&(g!=i)],g[ca&(g!=i)]) for i in np.unique(g[ca])]
    def report(b):
     return meanby(b[te].astype(float),g[te]).mean()
    affected=score(residual+perturb)
    bg=base>th;hit=affected>th
    rate=[report((affected>z)&(base<=z)) for z in cuts]
    vals=[report(base>z) for z in cuts]
    rows.append([h,lag,model,method,th,report(bg),report(hit),report(hit&~bg),report(bg&~hit),min(rate),max(rate),min(vals),max(vals)])
    if method=='max':
     ref=pd.read_csv(D/'native_stress.csv')
     rr=ref[(ref.seconds==h)&(ref.method==model)&(ref.scenario=='delay'+str(lag))].iloc[0]
     assert abs(rr.added-report(hit&~bg))<1e-8
t=pd.DataFrame(rows,columns='seconds imposed_delay model rule threshold bg disturbed added removed min_added max_added min_bg max_bg'.split())
t.to_csv(D/'delay.csv',index=False,float_format='%.9f')
print(t.query("seconds==96 and imposed_delay==8").round(4).to_string(index=False))
