"""S47's stage47 implementation, with original checkpoint replay on held-out histories."""
from train import *
from math47 import shifted
native=L.TCN
class SameTCN(native):
 forward=shifted
def enable():
 t=pd.read_csv(s.old.D/'timing.csv')
 assert t[t.variant==2].forward_error.max()<1e-5 and t[t.variant==2].gradient_error.max()<1e-6
 L.TCN=SameTCN
if __name__=='__main__':
 enable()
 search(int(sys.argv[2]))
