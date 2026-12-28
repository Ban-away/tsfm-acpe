from transfer27 import records,cases
from eval27 import *
def main():
 guard=lock('validation')
 a,x,b,short,gap=records();w=a['w'][b];g=a['g'][b];t=a['t'][b]
 assert short.sum()==197
 p=abs(w[:,-8:,1].mean(1)-w[:,56:64,1].mean(1))
 assert p.min()>=60 and p.max()<=600
 ref=np.load(O/'short.npz');old,err=source()
 # Apply the S26 fitted log-residual scale to the different sample without re-fitting.
 pack={'power':np.r_[old['power'],p],'f':np.r_[old['f'],a['f'][b]],'g':np.r_[old['g'],g]}
 ps=normalize(pack,np.concatenate([ref['power'],np.zeros((len(p),2,11))]))[-len(p):,:,3:]
 native=(x['y']-x['power'])[b][:,[1,5],3:];base=ref['power']
 linear=(x['y']-x['physics'])[b][:,[1,5],3:]
 hold=x['y'][b][:,[1,5],3:]
 bg=pd.read_csv(D/'background.csv').query("stratum=='cal' and rule=='single'").set_index('method')
 wid=np.empty_like(native);audit=[]
 for h,k in enumerate([2,6]):
  for card in [0,1]:
   u=np.load(R/f'transfer{k}_{card}.npz');assert np.array_equal(u['t'],t[card::2])
   wid[card::2,h]=u['width'];audit.append([card,k,len(u['t']),int(gap[card::2].min()),u['err']])
 write('grid_audit',audit,'worker patch points minimum_distance maximum_error')
 methods=['fixed','power','quantile','linear_peer','hold_peer','peer','inside','outside','blind']
 summary=[];bgrows=[];comp=[];results={};alarms={};brief=[]
 for method in methods:
  cut=bg.loc[method,'threshold']
  e=linear if method=='linear_peer' else (hold if method=='hold_peer' else native)
  if method in ('inside','outside','blind'):
   z=[np.load(R/f'validation_{method}_{card}.npz') for card in [0,1]]
   scale=np.empty_like(e)
   for card in (0,1):
    assert np.array_equal(t[card::2],z[card]['t'])
    scale[card::2]=z[card]['clean']
  elif method.endswith('peer'):scale=get_scale(e)
  elif method=='power':scale=ps
  elif method=='quantile':scale=.08+wid
  else:scale=np.ones_like(e)
  raw=local_scores(e/scale);fire=raw>cut
  for cohort,q in [('all',p>=0),('long',~short),('other',short),('lower',p<150),('higher',p>=150)]:
   probs=by(fire[q],g[q]);alarms[method,cohort]=probs
   bgrows.append([method,cohort,len(probs),q.sum(),sum(fire[q]),probs.mean(),fire[q].mean(),np.median((scale*cut)[q])])
  for tag,delta,K in cases(len(p)):
   v=e[None]+delta[None,:,:,None]*(K-K.mean(1,keepdims=True))[:,None,None,:]
   if method in ('inside','outside'):
    sc=np.empty_like(v,dtype='f')
    for card in (0,1):sc[:,card::2]=z[card][tag]
   elif method.endswith('peer'):sc=get_scale(v)
   else:sc=scale[None]
   # Require the correct signed set. No warning elsewhere, including the opposite sign at a different patch.
   labels=np.stack([K>0,K<0],axis=1)
   scores=v/sc
   calls=np.stack([scores.max(2)>cut,scores.min(2)<-cut],axis=2)
   match=(calls==labels[:,None]).all((2,3))
   if tag=='full':
    own=np.stack([(scores[i,:,:,i%8]*(1 if i>=8 else -1)).max(-1) for i in range(16)])
    flags=abs(scores).max(2)>cut
    same=((own>cut)&(flags.sum(-1)==1)&~fire[None]).mean(0)
    brief.append([method,by(same,g).mean()])
   direction=(calls|~labels[:,None]).all((2,3))
   unique=(match&~fire[None]).mean(0)
   arr=np.column_stack([~fire,(direction&~fire[None]).mean(0),unique])
   for cohort,q in [('all',p>=0),('long',~short),('other',short),('lower',p<150),('higher',p>=150)]:
    seg=by(arr[q],g[q]);results[method,tag,cohort]=seg[:,2]
    summary.append([method,tag,cohort,q.sum(),len(seg),*seg.mean(0),*interval(seg[:,2])])
 for target,control in [('inside','outside'),('inside','peer'),('inside','power'),('inside','blind'),('peer','linear_peer'),('peer','hold_peer')]:
  for cohort in ['all','other','long','higher','lower']:
   for tag in ['background','full','random','late','tenmin','pair','opposed']:
    delta=alarms[target,cohort]-alarms[control,cohort] if tag=='background' else results[target,tag,cohort]-results[control,tag,cohort]
    comp.append([target,control,tag,cohort,len(delta),sum(delta>1e-10),delta.mean(),*interval(delta)])
 write('grid_background',bgrows,'method cohort groups points hits balanced pooled median_threshold')
 write('grid',summary,'method change cohort points groups clean direction exact low high')
 write('grid_comparison',comp,'method baseline change cohort groups positive difference low high')
 write('grid_equivalent',brief,'method unique')
 print('COMPLETE grid')
if __name__=='__main__':main()
