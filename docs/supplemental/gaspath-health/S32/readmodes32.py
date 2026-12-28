from fit32 import *
def main():
 h=lock('readmodes');d=data();p=d['p'];g=d['g'];y=d['y'];pred=dict(np.load(R/'pred2.npz'))
 z=np.load(R/'thermal0.npz');P=predictors(d)['power'];pairs=[];rows=[]
 base=z['origin'][:,2::2]
 for j in [0,1]:
  f=np.load(R/f'modes{j}.npz')
  for tag in ['group','shared','contrast']:
   key=('r' if j else '')+tag
   v,i,loss=fit(np.c_[P,base,f[tag]],y,g,p);pred[key]=v;rows.extend([[key,a,loss[k],int(k==i)] for k,a in enumerate(alphas)])
   if not j:pairs.extend([(key,c) for c in ['filters','enriched','history','legacy','group','r'+tag] if key!=c])
 write('mode_grid',rows,'method penalty validation chosen')
 save('pred3',**pred)
 evaluate(d,pred,pairs,'modes')
 print('complete')
if __name__=='__main__':main()
