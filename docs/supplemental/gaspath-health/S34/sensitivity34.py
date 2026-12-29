from read34 import *
def main():
 h=lock('sensitivity')
 d=dict(np.load(R/'sample.npz'));g=d['g'];p=d['p'];y=d['y'];X=design(d)
 hist=X['stats'][:,-6:];prior=X['prior'];assert prior.shape[1]==37
 for name,ids in [('temperature',[0,1]),('lag8',[2,3]),('lag32',[4,5]),('both',[2,3,4,5])]:
  X[name]=np.c_[prior,hist[:,ids]]
 rows=[];trial=np.load(R/'models.npz')
 for mult in [.1,1,10]:
  err={}
  for k in ['prior','filter','stats','blocks','mean','temperature','lag8','lag32','both','whole','scaled','split','decay','halves','reverse','input','late','rdecay','shorter','longer']:
   pred=trial['prior'] if mult==1 and k=='prior' else regress(X[k],d,p==0,p>0,1e-4*37*mult/X[k].shape[1])
   if len(pred)==len(y):pred=pred[p>0]
   for phase in (1,2,3):
    ii=p==phase
    e=by(abs(pred[p[p>0]==phase]-y[ii]),g[ii])
    if k=='prior':err[phase]=e
    z=e-err[phase];idx=np.random.default_rng(202634).integers(len(z),size=(5000,len(z)))
    rows.append([mult,k,phase,len(z),e.mean(),z.mean(),*np.quantile(z[idx].mean(1),[.025,.975])])
 write('sensitivity',rows,'factor method phase groups mae delta low high')
 print('complete')
if __name__=='__main__':main()
