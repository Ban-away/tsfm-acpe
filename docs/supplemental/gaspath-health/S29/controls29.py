"""Additional descriptive controls specified after inspecting main scores. No model selection."""
from score29 import *
def main():
 lock=guard('controls')
 w,g,f,t=dataset()
 Y=block(center(w[:,:,9:10]))[:,:,0]
 i=f==2;c=f==1;tr=f==0
 tab=[];comp=[];stats=[];candidate={}
 old=np.load('runs/s24_codex/actual96.npz')
 assert np.allclose(old['y'][:,[1,5],2],Y[f<3])
 for card in (0,1):
  path=label(card)
  base=np.load(R/f'base{card}.npz');ref=base['ref'];sc=base['scale']
  X,K,L,err,tail=inputs(card,w,g,f)
  assert np.max(abs(L-base['linear']))<1e-8
  allpred={'linear':(L,None)}
  if card==0:
   for name in ('physics','power'):
    allpred['old_'+name]=(old[name][:,[1,5],2],None)
  for m,u,s in options(card):
   if m in ('ridge','query','uniform','instant','external','plain','standalone','dense'):
    allpred[m]=(u,s)
  for m,(u,s) in allpred.items():
   e=Y[:len(u)]-u;ix=np.flatnonzero(i);gr=g[ix];train=tr[:len(e)]
   scales={'global':np.ones_like(u),'shared':sc[:len(e)],'own':plain_scale(X[:len(u)],K[:len(u)],e,g[:len(u)],train)}
   if s is not None:scales['native']=s
   for typ,ss in scales.items():
    pk,k,q=fitcut(e,ss,g[:len(e)],np.flatnonzero(c))
    a=by(rates(e[ix],q[ix],np.array([.25,88/96]),2.),gr)
    # This second calculation uses later background to match the budget, for description only.
    b=matched(e[ix],ss[ix],gr,.03)
    v=by(abs(e[ix,1]),gr)
    tab.append([path,m,typ,len(a),v.mean(),*a.mean(0)[:3],*b.mean(0)[1:3],np.median(q[ix,1])])
    candidate[path,m,typ]=np.column_stack([v,a[:,:3],b[:,1:3]])
  for name in ('ridge','query','uniform','plain','standalone','dense'):
   u,s=allpred[name];pk,k,q=fitcut(Y-u,s,g,c)
   for label0,i0 in [('cal',c),('late',i)]:
    z=by(np.column_stack([pk[i0]>k,abs(Y[i0,1]-u[i0,1]),q[i0,1]]),g[i0])
    bg=z[:,0];share=np.sort(bg)[-3:].sum()/max(sum(bg),1.e-10)
    wt=counts(g[i0]);vv=pk[i0]
    h=np.unique(g[i0],return_counts=True)[1]
    stats.append([path,name,label0,len(bg),sum(bg>0),share,bg.mean(),(vv>k).mean(),sum(bg[h<20])/max(sum(bg),1.e-10),1/(wt@wt)])
  for a,b in [('query','uniform'),('query','plain'),('query','external'),('query','standalone'),('query','dense'),('query','ridge'),('ridge','linear'),('plain','standalone'),('plain','dense'),('plain','ridge')]+([('ridge','old_physics'),('plain','old_power'),('plain','old_physics')] if not card else []):
   for kind in ['shared','own','native']:
    if (path,b,kind) not in candidate:continue
    for j,key in enumerate(['mae96','background','detection','both','matched_hit','matched_both']):
     delta=candidate[path,a,kind][:,j]-candidate[path,b,kind][:,j]
     comp.append([path,a,b,kind,key,len(delta),np.sum(delta<0),delta.mean(),*ci(delta)])
 for j,key in enumerate(['mae96','background','detection','both','matched_hit','matched_both']):
  for m in ['query','plain','ridge','standalone','dense']:
   delta=candidate['M',m,'native'][:,j]-candidate['P',m,'native'][:,j]
   comp.append(['M-P',m,m,'native',key,len(delta),np.sum(delta<0),delta.mean(),*ci(delta)])
 write('controls',tab,'path method scale groups mae96 background detection both matched_hit matched_both q96_median')
 write('paired',comp,'path method control scale metric groups negative delta low high')
 write('concentration',stats,'path method cohort groups triggered top3_share background pooled_bg under20_share inverse_sq_weight')
 print('COMPLETE controls')
if __name__=='__main__':main()
