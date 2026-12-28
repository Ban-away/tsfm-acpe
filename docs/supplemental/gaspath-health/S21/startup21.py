from base21 import *
def split(x):
 return x[:,24:].mean(1)-x[:,:24].mean(1)
def scan(x):
 s=np.stack([(np.median(x[:,k:],axis=1)-np.median(x[:,:k],axis=1))*np.sqrt(k*(48-k))/24 for k in range(6,43)],axis=1)
 return s[np.arange(len(x)),abs(s).argmax(1)]
def main():
 lock=guard('admission')
 d=load();heads=np.flatnonzero(d['step']==0);idx=heads[:,None]+np.arange(48)
 assert np.all(d['grp'][idx]==d['grp'][heads,None])
 u=d['r'][idx];p=d['period'][heads];late=p==2;case=d['case'][heads];rows=[];results=[]
 for name,f in [('half',split),('scan',scan)]:
  s=f(u);cut=np.quantile(abs(s[p==0]),.95,method='higher');quiet=abs(s)<=cut
  for i in range(3):
   a=p==i
   rows.append([name,i,cut,a.sum(),sum(a&~quiet),sum(case&a&~quiet)])
  for hour in [0,3,6,12,18,21,'linear']:
   wave=(np.arange(48)+.5)/48 if hour=='linear' else (np.arange(48)>=hour*2)
   for amp in [2,4]:
    hit=[]
    for sign in (-1,1):
     v=f(u+sign*amp*wave)
     if hour==0:assert np.max(abs(v-s))<1e-8
     hit.append(sum(quiet&late&(sign*v>cut)))
    results.append([name,hour,amp,late.sum(),sum(late&quiet),*hit,sum(hit)/(2*late.sum())])
 write('admission_bg',rows,'rule period cut segments flags flagged_case')
 write('admission',results,'rule onset_hour magnitude segments originally_quiet negative_hits positive_hits fraction')
 print('COMPLETE',len(results))
if __name__=='__main__':main()
