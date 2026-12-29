from relation42 import *
if __name__=='__main__':
 card=int(sys.argv[1]);lock=guard(f'controls{card}')
 train(data(),'pre',[['postself','shared'][card]])
 print('done')
