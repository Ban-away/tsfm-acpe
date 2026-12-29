"""Check aggregate consistency without company telemetry, PyTorch or a database."""
import csv,math
from pathlib import Path
D=Path(__file__).parent
def read(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def index(file,keys):
    rows=read(file)
    z={tuple(r[x] for x in keys.split()):r for r in rows}
    assert len(rows)==len(z) and len(z)>0
    return z
def check(a,b,tol=1e-8):
    assert abs(float(a)-float(b))<tol,(a,b)
scope=index('scope','phase subset')
for k,(n,h) in enumerate([(9100,327),(7945,58),(17899,435),(832,30),(19353,190)]):
    q=str(k)
    assert int(scope[q,'all']['windows'])==n and int(scope[q,'active']['windows'])==h
    assert sum(int(scope[q,l]['windows']) for l in ['active','history','quiet'])==n
    check(scope[q,'all']['cut'],165.5789432526)
for k in ['net0','net1','message0','message1']:
    r=read(k)[0]
    assert int(r['unique'])==55094
    for name in ['native_error','isolation','leakage','zero','reference_error']:
        assert abs(float(r.get(name,0)))<.002
for prefix in ['','tau32_']:
    z=index(prefix+'message_mae','phase subset method')
    for a in read(prefix+'internal'):
        check(z[a['phase'],a['subset'],a['method']]['segment_mae'],a['segment_mae'])
    for k in ['paired','message_pair']:
        for a in read(prefix+k):
            def err(m):return float(z[a['phase'],a['subset'],m]['segment_mae'])
            if a['control']=='zero':
                tag=a['method'][len('interaction'):]
                v=err('m16'+tag)-err('native'+tag)-err('random_m16'+tag)+err('random_native'+tag)
            else:v=err(a['method'])-err(a['control'])
            check(v,a['delta'])
            assert int(a['wins'])<=int(a['groups']) and float(a['low'])<=float(a['high'])
    for a in read(prefix+'gain'):
        if a['readout']=='unchanged':check(abs(float(a['slope']))*float(a['raw_shift']),a['final_shift'])
        assert 0<=float(a['ceiling'])<=float(a['final_shift'])+1e-8
    for file in ['physical','latent','message']:
        t=index(prefix+file+'_result','method rule phase subset')
        for key,a in t.items():
            if key[2:] == ('1','all'):assert float(a['bg'])<=.0100001
            for name in ['speed','pressure','temp']:
                for suffix in ['hit','half','double']:
                    assert 0<=float(a[name+'_'+suffix])<=1-float(a['bg'])+1e-8
            if file=='message':check(a['temperature'],z[a['phase'],a['subset'],a['method']]['segment_mae'])
        for a in read(prefix+file+'_pooled'):
            check(float(a['alarms'])/int(a['n']),a['bg'])
    levels=index(prefix+'physical_result','method rule phase subset')
    for a in read(prefix+'exponents'):
        if float(a['power']) in (0,1):
            b=levels['state','fixed' if float(a['power'])==0 else 'condition',a['phase'],a['subset']]
            for col in 'bg speed_hit pressure_hit temp_hit temp_double temp_limit'.split():check(a[col],b[col])
    for a in read(prefix+'scale_interval'):
        k=a['metric']
        check(float(levels['state','condition',a['phase'],'active'][k])-float(levels['state','fixed',a['phase'],'active'][k]),a['delta'])
    t=index(prefix+'onset','method phase subset')
    for (method,p,sub),a in t.items():
        if p=='1' and sub=='all':assert float(a['bg'])<=.0100001
        if method=='reserve':
            if p=='1' and sub=='all':
                assert float(a['original'])<=.0080001 and float(a['auxiliary'])<=.0020001
            assert float(a['bg'])<=float(a['original'])+float(a['auxiliary'])+1.e-8
    for a in read(prefix+'onset_pair'):
        k=a['metric']
        if k=='hold':k='early16'
        check(float(t['reserve',a['phase'],a['subset']][k])-float(t['level',a['phase'],a['subset']][k]),a['delta'])
    print(prefix or 'main',len(z),'MAE rows and',len(t),'onset contrasts checked')
print('S36 aggregate verification OK')
