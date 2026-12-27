from three_review import *
sub=np.linspace(0,len(ev)-1,139,dtype=int)
short,seq=inputs()
assert not short[:,[0,4,5,9,13]].any() and not seq[:,::4].any()
vectors={k:emb(i)[ev[sub]] for i,k in enumerate(kinds[:4])}
vectors['shortOnly']=np.zeros_like(vectors['pre'])
rows=[];audit=[];p6=[]
for g,m in list(groups.items())+[('cal',cal),('late',te)]:
 power=x[q[m],1];command=x[q[m],0]
 p6.append([g,len(power),np.corrcoef(power,command)[0,1],(abs(command-power)<=100).mean(),np.median(abs(command-power)/np.maximum(abs(power),1))])
for g,m in groups.items():
 h=torch.tensor(scaled(short,m)[ev[sub]])
 vectors['raw']=scaled(seq,m)[ev[sub]]
 for job in jobs():
  if job[0]!=g:continue
  name=key(job)
  ck=torch.load(R/(name+'.pt'),map_location='cpu',weights_only=True)
  net=Net(job[2]);net.load_state_dict(ck['net'])
  with torch.no_grad():out=net(h,torch.tensor(vectors[job[2]])).numpy()*ck['scale']
  v=get(*job)[sub]
  assert np.allclose(out,v,rtol=3e-5,atol=.0005)
  audit.append([name,len(sub),abs(v-out).max()])
for k in kinds:
 for stage in ['short','direct']:
  v=np.zeros_like(y[q])
  v[ev]=np.mean([get('all',stage,k,sd) for sd in (42,123,789)],0)
  if stage=='short':
   for j in np.split(I,np.where(s[1:]!=s[:-1])[0]+1):v[j]=np.cumsum(v[j],axis=0)
  for w in ws:
   for label,mask in [('cal',cal),('late',te)]:
    j=I[mask&(age>=w)]
    Y=y[q[j]]-y[q[j-w]]
    err=Y-(v[j]-v[j-w])
    agg=by(abs(err),s[j]).mean(0)
    rows.append([stage,k,label,5*w,len(j),*agg[:3],agg[3:].mean()])
z=pd.DataFrame(rows,columns='stage model period minutes points common speed pressure local'.split())
z.to_csv(D/'drift.csv',index=False,float_format='%.9f')
pd.DataFrame(audit,columns='task n max_error'.split()).to_csv(D/'checkpoints.csv',index=False,float_format='%.9f')
p=pd.DataFrame(p6,columns='role n correlation within100 median_relative_discrepancy'.split())
p.to_csv(D/'command.csv',index=False,float_format='%.8f')
print(p.round(4))
print(z.query("period=='late' and model=='pre'").round(5).to_string(index=False))
print('verified',len(audit),max(a[-1] for a in audit))
