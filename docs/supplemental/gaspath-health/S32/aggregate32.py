"""Read-only yearly quality summaries. Table specified by the operator. Supply access via stdin."""
from base32 import *
import re,http.client
q=["WITH arrayMap(v->ifNull(v,nan),[P220_mean,P221_mean,P222_mean,P223_mean,P224_mean,P227_mean,P228_mean,P229_mean]) AS z, arraySort(z) AS u, abs(P279_mean-arrayAvg(z)) AS d, abs(P279_mean-arrayAvg(arraySlice(u,2,6))) AS trim, abs(P279_mean-arrayAvg(arrayFilter((v,i)->i!=4,z,arrayEnumerate(z)))) AS seven\nSELECT toYear(timestamp) AS yr,count(),avg(d),countIf(d<=0.01),countIf(d>1),avg(trim),avg(seven),countIf(d<=0.1)\nFROM {source}\nWHERE P155_mean>1000 AND P262_mean>5000 AND P263_mean>7000 AND P279_mean>200 AND arrayAll(v->ifNull(isFinite(v),0),z)\nGROUP BY yr ORDER BY yr","WITH arrayMap(v->ifNull(v,nan),[P220_mean,P221_mean,P222_mean,P223_mean,P224_mean,P227_mean,P228_mean,P229_mean]) AS z, arraySort(z) AS u, abs(P279_mean-arrayAvg(z)) AS d, abs(P279_mean-arrayAvg(arraySlice(u,2,6))) AS trim, abs(P279_mean-arrayAvg(arrayFilter((v,i)->i!=4,z,arrayEnumerate(z)))) AS seven\nSELECT toYear(timestamp),count(),round(avg(d),3),countIf(abs(P279_mean-(arraySum(z)-z[1])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[2])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[3])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[4])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[5])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[6])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[7])/7)<0.1),countIf(abs(P279_mean-(arraySum(z)-z[8])/7)<0.1),countIf(trim<=0.1) FROM {source} WHERE P155_mean>1000 AND P262_mean>5000 AND P263_mean>7000 AND P279_mean>200 AND arrayAll(v->ifNull(isFinite(v),0),z)\nAND d>1 GROUP BY toYear(timestamp) ORDER BY toYear(timestamp)"]
def main():
 h=lock('agg')
 table=sys.argv[1]
 assert re.fullmatch('[a-zA-Z0-9_]+[.][a-zA-Z0-9_]+',table)
 user,pwd=input().split()
 for sql,key,header in zip(q,['mean','exclusion'],['year total mae within001 above1 trim_mae drop4_mae within01','year above1 mae omit1 omit2 omit3 omit4 omit5 omit6 omit7 omit8 trimmed']):
  path=D/(key+'.csv')
  if path.exists():continue
  c=http.client.HTTPConnection('127.0.0.1',8123,timeout=95)
  c.request('POST','/?readonly=1&max_threads=2&max_execution_time=85&max_memory_usage=1000000000',body=sql.format(source=table),headers={'X-ClickHouse-User':user,'X-ClickHouse-Key':pwd})
  res=c.getresponse();raw=res.read().decode();assert res.status==200,res.status
  rows=[list(map(float,row.split())) for row in raw.strip().splitlines()]
  write(key,rows,header)
if __name__=='__main__':main()
