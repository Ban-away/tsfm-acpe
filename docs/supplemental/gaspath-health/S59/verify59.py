"""Check tables offline with the standard library only."""
import csv,math
from pathlib import Path
assert not __import__('sys').flags.optimize
def rows(name,count,key):
    with (Path(__file__).parent/(name+'.csv')).open(encoding='utf8') as f:a=list(csv.DictReader(f))
    assert len(a)==count==len({tuple(r[k] for k in key.split()) for r in a}), (name,len(a))
    for r in a:
        for k in r:
            if k not in 'clock condition outcome model channel mode metric control'.split():
                r[k]=float(r[k]);assert math.isfinite(r[k])
    return a
def near(x,y):
    assert abs(x-y)<1e-10,(x,y)
def main():
    for r in rows('limits',13,'model'):
        assert 0<r['calibration']<=.01+1e-12
        for c in 'NPT':near(r['bound'+c],r[c]*r['joint'])
    a=rows('audit',2,'clock')
    assert set(r['gpu'] for r in a)=={0,1}
    for r in a:
        assert r['power']<.001 and max(v for k,v in r.items() if k not in ['clock','gpu','power'])<1e-7
    f=rows('isolation',1,'gap_seconds')[0]
    assert f['cal_groups']==17 and f['cal_windows']==7859 and f['historical_checks']==52315
    assert f['gap_seconds']==100 and f['power_error']<.001 and f['replay']<1e-7
    for r in rows('transfer',192,'clock condition model channel'):
        assert abs(r['fine']-r['coarse'])-1e-9<=r['combined']<=r['fine']+r['coarse']+1e-9
    E=rows('loss',1024,'clock condition outcome model channel')
    G=rows('gaps',1344,'clock condition outcome control channel')
    X=rows('rates',216,'clock condition model mode')
    M=rows('monitor',1484,'clock condition model mode metric')
    T='parallel_pre'
    q={(r['clock'],r['condition'],r['outcome'],r['channel'],r['model']):r for r in E}
    for r in E:
        near(r['F']-r['D'],r['G']);near(1-r['D']/r['F'],r['reduction'])
        if r['channel']=='risk':
            for key in ['D','F']:
                near(r[key],sum(q[r['clock'],r['condition'],r['outcome'],ch,r['model']][key]/s for ch,s in zip(('speed','pressure','temp'),(20,5,1)))/3)
    for r in G:
        k=(r['clock'],r['condition'],r['outcome'],r['channel'])
        p=q[k+(T,)];c=q.get(k+(r['control'],))
        near(r['advantage']-r['remaining'],r['interaction'])
        near(r['interaction'],p['G']-(0 if c is None else c['G']))
        for key,z in [('D','advantage'),('F','remaining')]:
            near(1-p[key]/(p[key]+r[z]),r['reduction_'+key])
            if c:near(c[key]-p[key],r[z])
    V={(r['clock'],r['condition'],r['model'],r['mode']):r for r in X}
    for r in M:
        k=r['clock'],r['condition'];b=r['mode'];m=r['model'];j=r['metric']
        near(r['candidate'],V[k+(T if b=='original' else m,'D')][j])
        near(r['baseline'],V[k+(m,{'original':'D','own':'F','fixed':'fixed'}[b])][j])
        near(r['candidate']-r['baseline'],r['delta'])
    for x in E+M+G:assert x['lo']<=x['hi']
    pooled={f+'_'+k for f in ('rand','tcn','gru') for k in ('mean','ensemble')}
    for clock in ('original','other'):
        for cond in ('first96','active480','all480'):
            p=q[clock,cond,'block','risk',T]
            d={r['control']:r for r in G if (r['clock'],r['condition'],r['channel'],r['outcome'])==(clock,cond,'risk','block')}
            seeds={m for m in d if m[-1].isdigit()}
            assert len(seeds)==9 and len(d)==21
            print(clock,cond,'base',sum(d[m]['reduction_D']>=.03 and d[m]['lo_D']>0 for m in set(d)-seeds),sum(d[m]['advantage']>0 for m in seeds),
                  'self',p['reduction']>=.03 and p['lo']>0,'interactions',sum(d[m]['lo']>0 for m in pooled),sum(d[m]['interaction']>0 for m in seeds),
                  'remaining',sum(d[m]['reduction_F']>=.03 and d[m]['lo_F']>0 for m in set(d)-seeds))
            if cond=='first96':continue
            for b in ('own','fixed'):
                t=[r for r in M if (r['clock'],r['condition'],r['model'],r['mode'])==(clock,cond,T,b)]
                assert len(t)==7
                print('monitor',b,sum(round(r['delta'],10)<=0 if r['metric']=='bg' else round(r['delta'],10)>=0 for r in t),'/ 7')
    print('AGGREGATES OK')
if __name__=='__main__':main()
