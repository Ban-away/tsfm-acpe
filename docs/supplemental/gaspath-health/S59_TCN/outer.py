"""Report the pre-readout loss of each inner choice on its own held-out segments."""
from verify import read, close
from statistics import mean
import csv,sys
def summary():
    assert __debug__
    grid = read('validation',2304)
    fixed = read('choices',5)
    def observed(fold, rate, epoch):
        # Single-exclusion runs scored every candidate. Read ONLY the locked choice and old setting.
        values = {int(x['seed']):float(x['loss']) for x in grid
                  if int(x['outer']) == 4 and int(x['valid']) == fold
                  and float(x['lr']) == rate and int(x['epoch']) == epoch}
        assert set(values) == {42,123,789}
        return mean(values.values())
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['outer','segments','lr','epoch','reference','selected','reduction'])
    a=b=0.
    for j,n in enumerate((7,7,6,7)):
        r=fixed[j]
        assert int(r['outer'])==j
        lr,ep=float(r['lr']),int(r['epoch'])
        old=observed(j,.002,20)
        new=observed(j,lr,ep)
        a+=n*old/27
        b+=n*new/27
        writer.writerow([j,n,lr,ep,old,new,1-new/old])
    close(a,fixed[4]['reference_loss'])
    writer.writerow(['all',27,'per-fold','per-fold',a,b,1-b/a])
if __name__=='__main__':summary()
