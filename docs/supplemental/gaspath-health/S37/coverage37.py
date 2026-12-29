"""Read-only coverage check. Pipe three lines via stdin from the protected host.
Input: local HTTP endpoint, username and password. Provide the qualified minute and
second source names via S37_MIN_TABLE and S37_SEC_TABLE in the protected shell.
Only identifiers are accepted. Neither credentials nor source names are written.
"""
import csv,os,sys,re,requests
from pathlib import Path
def main():
 url,user,pw=[sys.stdin.readline().strip() for _ in range(3)]
 assert re.fullmatch(r'http://(?:127[.]0[.]0[.]1|localhost):[0-9]+/?',url)
 rows=[]
 fields=[51,428,429,434,435,436,439,440,441,449,450,451,452,497,498]
 for grain in ['min','sec']:
  src=os.environ['S37_'+grain.upper()+'_TABLE']
  if not re.fullmatch(r'[A-Za-z0-9_]+[.][A-Za-z0-9_]+',src):raise ValueError('identifier')
  cols=['P%d_mean'%j for j in fields]
  items=['count()']+[f'count({k}),countIf(({k})!=0)' for k in cols]
  sql='SELECT '+','.join(items)+' FROM '+src+' FORMAT TabSeparated'
  r=requests.post(url,params={'readonly':1,'max_threads':2},auth=(user,pw),data=sql.encode(),timeout=90)
  if r.status_code!=200:raise RuntimeError('query failed')
  a=list(map(int,r.text.strip().split('\t')))
  assert len(a)==1+2*len(fields)
  for i,k in enumerate(fields):
   present,nonzero=a[2*i+1:2*i+3]
   assert 0<=nonzero<=present<=a[0]
   rows.append((grain,'P%d'%k,a[0],present,nonzero))
 with Path(__file__).with_name('coverage.csv').open('w',newline='') as file:
  w=csv.writer(file,lineterminator='\n');w.writerow('grain field rows present nonzero'.split());w.writerows(rows)
if __name__=='__main__':main()
