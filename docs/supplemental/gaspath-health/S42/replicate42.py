import relation42 as rr
from base42 import *
if __name__=='__main__':
 card=int(sys.argv[1]);lock=guard(f'replica{card}')
 rr.seeds=[422,423,424]
 rr.train(data(),'pre',['self','link'] if not card else ['postself'])
 print('done',flush=True)
