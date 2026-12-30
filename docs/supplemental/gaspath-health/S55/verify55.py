"""Offline checks for the anonymous tables. No private data needed."""
import csv,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
main=['common','history','last','tail']+[k+'_'+mode for k in ('rand','tcn','gru') for mode in ('mean','ensemble')]
equal=['tail','history_tail','last_tail']+main[4:]
single=[k+str(q) for k in ('rand','tcn','gru') for q in (42,123,789)]
allc=list(dict.fromkeys(main+equal+single))
pre='parallel_pre'
fields='bg N P T rampN rampP rampT'.split()
def read(name,n):
    with (D/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
        assert len(rows)==n,(name,len(rows))
        for r in rows:
            assert None not in r and all(r.values())
            for k,x in r.items():
                if k not in ('clock','subset','control','model','metric','channel'):assert math.isfinite(float(x))
        return rows
def close(a,b):
    assert abs(float(a)-float(b))<1e-9,(a,b)
def passed(row):
    val=round(float(row['delta']),10)
    return val<=0 if row['metric']=='bg' else val>=0
def main_check():
    assert hashlib.sha256((D/'protocol.md').read_bytes()).hexdigest()=='3f6dca23be085921d609d707989107cd214ef45ba3efcfa0d04906c6ef43a9bf'
    isorow=read('isolation',1)[0]
    assert [int(isorow[k]) for k in 'source_groups fit_groups fit_windows cal_groups cal_windows late_groups overlap gap_seconds'.split()]==[28,27,8719,17,7859,41,0,100]
    assert float(isorow['path_error'])<.001
    meta=[r for j in range(2) for r in read('cache'+str(j),5)]
    assert len(set(r['model'] for r in meta))==10
    for j in (0,1):
        assert sum(int(r['new_windows']) for r in meta if int(r['gpu'])==j)==2*7859
    assert max(float(v) for r in meta for k,v in r.items() if k.endswith('error'))<.003
    for r in read('limits',19):
        assert float(r['calibration'])<=.01+1e-12
        for k in 'NPT':close(float(r['joint'])*float(r[k]),r['bound'+k])
    for r in read('audit',4)+read('replay',4):
        for k,x in r.items():
            if k.endswith('error'):assert float(x)<(.001 if k=='path_error' else 1e-8)
    met={(r['clock'],r['subset'],r['model']):r for r in read('metrics',88)}
    pairs={(r['clock'],r['subset'],r['control'],r['metric']):r for r in read('contrasts',588)}
    dg={(r['clock'],r['subset'],r['model'],r['channel']):r for r in read('distance',264)}
    assert (len(met),len(pairs),len(dg))==(88,588,264)
    for clock,sub,n,g in [('original','all',17708,30),('other','all',17652,30),('original','active',533,30),('other','active',504,29)]:
        for m in [pre]+allc:
            a=met[clock,sub,m]
            assert (int(a['windows']),int(a['groups']))==(n,g)
            assert 0<=float(a['bg'])<=1
            for ch in 'NPT':
                b=dg[clock,sub,m,ch]
                assert 0<=float(b['channel_bg'])<=float(a['bg'])+1e-12
                for kind,k in [('const',ch),('ramp','ramp'+ch)]:
                    close(float(b[kind+'_reach'])-float(b[kind+'_blocked']),a[k])
                    assert 0<=float(a[k])<=1.-float(a['bg'])+1e-12
            if m.endswith('_mean'):
                for k in fields:close(a[k],sum(float(met[clock,sub,m.split('_')[0]+str(q)][k]) for q in (42,123,789))/3)
            if m==pre:continue
            for k in fields:
                row=pairs[clock,sub,m,k]
                close(row['candidate'],met[clock,sub,pre][k])
                close(row['baseline'],a[k])
                close(row['delta'],float(row['candidate'])-float(row['baseline']))
                assert float(row['lo'])<=float(row['hi']) and int(row['better'])+int(row['worse'])<=g
        passes=[m for m in allc if all(passed(pairs[clock,sub,m,k]) for k in fields)]
        print(clock,sub,'primary /10, matched /9, individual /9',*[len(set(group)&set(passes)) for group in (main,equal,single)])
    print('Verified all four strata and 588 paired comparisons')
if __name__=='__main__':main_check()
