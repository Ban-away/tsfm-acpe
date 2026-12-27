from native10 import history
from review10 import *
def process(h):
 ids,ss,g,(tr,ca,te),Y,P,H=align(h)
 saved=np.load(R/f'state{h}.npz')
 result={k:saved[k] for k in ['phys','combined','combined_history_0']}
 w=history(raw[ids,192:256]);b=w[:,-8:].mean(1)
 d=b-w[:,-16:-8].mean(1)
 p=(ss+4.5)[None,:,None]
 proposals={'linear':d[:,None]*p/8,'decay':d[:,None]*(1-np.exp(-p/16))*2}
 for rd in range(4):
  f=np.load(R/f'native{rd}.npz')
  lookup={j:i for i,j in enumerate(f['ids'])}
  ix=[lookup[j] for j in ids]
  for mode in ['group','uni']:
   proposals[mode+str(rd)]=f[mode][ix][:,ss]
 records=[]
 for kind,v in proposals.items():
  for base in ['phys','combined']:
   # Nonnegative continuation weight is set using calibration segments only.
   levels=np.linspace(0,1.5,31)
   def score(level):
    return meanby(abs(result[base][ca]+level*v[ca]-Y[ca]).mean(1),g[ca]).mean(0)
   loss=np.stack([score(level) for level in levels])
   gain=levels[loss.argmin(0)]
   result[base+'_'+kind]=result[base]+gain*v
   records.append([h,base,kind,*gain])
  result['direct_'+kind]=result['phys']+v
 pd.DataFrame(records,columns='seconds base continuation speed pressure temp trim'.split()).to_csv(D/f'gain{h}.csv',index=False)
 atomic(R/f'continuation{h}.npz',ids=ids,ss=ss,**result)
if __name__=='__main__':
 for h in [32,96]:process(h)
