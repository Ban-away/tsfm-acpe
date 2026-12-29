"""Check identical elapsed-time bands and probe direction; retrospective only."""
from matched37 import *
def main():
 z=blocks()
 rows=[]
 for lo,hi in [(7,14),(30,120)]:
  for mode in ['same','different']:
   diff=links(z,1.,mode=='same',(lo,hi))
   gr=diff.groupby(['left','right'])
   n=gr.size();med=gr.median()[n>=5];temp=med['T'];probe=med.filter(regex='^probe')
   up=(probe>0).sum(1);down=(probe<0).sum(1)
   q=([temp.median(),abs(temp).median(),med.day.median(),sum(temp>0),sum(up==8),sum(down==8),sum((temp>0)&(up>=6)),sum((temp<0)&(down>=6)),sum((temp>0)&(up==8)&(med.CP<0)&(med.F>0))] if len(temp) else [None]*9)
   rows.append([mode,lo,hi,len(diff),sum(n[n>=5]),len(temp),*q])
 out=pd.DataFrame(rows,columns='pairing min_day max_day pairs used_pairs groups median_T median_abs_T median_days T_up all_up all_down six_up_T_up six_down_T_down eight_up_CP_down_F_up'.split())
 print(out.to_string(index=False))
 out.to_csv(D/'horizon.csv',index=False,float_format='%.9f')
if __name__=='__main__':main()
