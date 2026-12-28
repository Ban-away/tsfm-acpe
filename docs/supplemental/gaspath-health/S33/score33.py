from prepare33 import *
def results(pred,raw,d,label='internal'):
 trials=[];pairs=[]
 for k in ['inside','sym','drive','outside','small','rinside','routside']:
  for rate in [1,3]:
   key=k+str(rate);a=[raw[key+'_'+str(i)] for i in [42,123,789]]
   pred[key]=np.mean(a,axis=0)
   for i,z in zip([42,123,789],a):
    for phase in np.unique(d['p'][d['p']>0]):
     for tag,m in [('all',d['p']==phase),('up',(d['p']==phase)&(d['dp']>=60)),('down',(d['p']==phase)&(d['dp']<=-60))]:
      q=by(abs(z[m]-d['y'][m]),d['g'][m]);trials.append([key,i,phase,tag,len(q),q.mean()])
   pairs.extend([(key,b) for b in ['prior','filter','random','sym'+str(rate),'outside'+str(rate),'rinside'+str(rate),'drive'+str(rate),'small'+str(rate)] if b!=key])
 write(label+'_seeds',trials,'model seed phase subset groups mae')
 evaluate(d,pred,pairs,label)
 return pred
def main():
 h=lock('score');d=get()
 trials=pd.concat([pd.read_csv(D/f'train{k}.csv') for k in (0,1)])
 assert len(trials)==trials.trial.nunique()==42 and trials.zero.max()<2e-5
 raw={k:np.load(R/(k+'.npz'))['pred'].astype(float) for k in trials.trial}
 pred=results(dict(np.load(R/'pred.npz')),raw,d)
 save('outputs',**pred)
 print('complete')
if __name__=='__main__':main()
