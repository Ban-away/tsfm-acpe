from sample41 import *
def main():
 lock=open(R/'more.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cols=[81,82,84,85,140,196,86,155]
 if not (R/'extra_min.npz').exists():
  t,x=query(cols,'');assert np.array_equal(t,times())
  np.savez(R/'extra_min.npz',cols=cols,x=x)
 a=np.load(R/'extra_min.npz');assert list(a['cols'])==cols
 from matched37 import minute
 m,q=minute();X=a['x']
 assert np.array_equal(q(86),X[:,6],equal_nan=True) and np.array_equal(q(155),X[:,7],equal_nan=True)
 rows=[]
 for label,g in [('all',np.ones(len(m),bool)),('usable',m.usable.to_numpy())]:
  for j,k in enumerate(cols):
   rows.append([label,k,g.sum(),np.isfinite(X[g,j]).sum(),sum(X[g,j]==0)])
 save('support',rows,'sample channel minutes finite zero')
if __name__=='__main__':main()
