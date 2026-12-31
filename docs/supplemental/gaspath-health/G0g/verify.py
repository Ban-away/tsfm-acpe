"""Reconcile the published ledger and previous S54 tables. Standard library only."""
from pathlib import Path
import csv,json,math,sys
root=Path(__file__).resolve().parent
D=json.loads((root/'ledger.json').read_text())
channels=('speed','pressure','temp','joint')
scales=(20.,5.,1.)
pre='parallel_pre'
seeds=('42','123','789')
files={}
def close(x,y):
    assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<1e-8,(x,y)


def read(file):
    with (root.parent/'S54'/(file+'.csv')).open(encoding='utf-8-sig',newline='') as src:
        for r in csv.DictReader(src):
            if r['condition']=='active480':
                files[r['clock'],r['control'],r.get('channel','joint')]=r


def reconcile():
    assert __debug__
    read('effects');read('path')
    assert D['audit']['S54_n']==88
    for k,v in D['audit'].items():
        if not k.endswith('_n'):assert v<1.e-8
    decision=True
    n=0
    for tag in ('original','other'):
        q=D[tag]
        assert (q['windows'],q['groups'])==dict(original=(533,30),other=(504,29))[tag]
        m=q['models']
        for key in m:
            for ch in channels:
                z=m[key][ch]
                if key!='tail':
                    close(z['mae'][0],m['tail'][ch]['mae'][0]-z['B'][0]+z['R'][0]+z['O'][0])
                    close(sum(z[k][0] for k in ('B_rate','R_rate','O_rate','tie')),1.)
                    assert z['zero_base_loss'][0]==0
                if key.endswith('_mean'):
                    for name in z:close(z[name][0],sum(m[key[:-5]+s][ch][name][0] for s in seeds)/3)
                if key==pre:continue
                row=files[tag,key,ch];n+=1
                assert (int(row['windows']),int(row['groups']))==(q['windows'],q['groups'])
                close(z['mae'][0],float(row['baseline']))
                close(m[pre][ch]['mae'][0],float(row['pretrained']))
                if key=='tail':continue
                c=q['contrasts'][key][ch]
                for x,y in zip(c['G'],('delta','hi','lo')):close(x,-float(row[y]))
                close(c['reduction'],float(row['reduction']))
                assert c['wins']==int(row['lower'])
                close(c['G'][0],sum(c[k][0] for k in ('B','R','O')))
                close(c['H'][0],c['R'][0]-.5*c['G'][0])
                for k in ('B','R','O'):
                    close(c[k][0],(1 if k=='B' else -1)*(m[pre][ch][k][0]-z[k][0]))
                if ch=='joint':
                    for k in ('G','B','R','O','H'):
                        close(c[k][0],sum(q['contrasts'][key][cc][k][0]/scale/3 for cc,scale in zip(channels,scales)))
                else:
                    for x,y in zip(c['contribution'],c['G']):close(x,y/3/scales[channels.index(ch)])
        for f in ('rand','tcn'):
            def joint(j):return q['contrasts'][f+j]['joint']
            net=all(joint(s)['G'][0]>0 for s in seeds)
            half=all(joint(s)['H'][0]>0 for s in seeds)
            for suffix in ('_ensemble','_mean'):
                row=joint(suffix)
                net=net and row['G'][1]>0 and row['reduction']>=.03
                half=half and row['H'][1]>0
            assert q['decision'][f]==dict(net_advantage=net,major_reverse=net and half)
            print(tag,f,'net',net,'reverse majority',net and half)
            decision=decision and net and half
    assert n==88 and decision==D['support']
    print('Verified',n,'rows. Reverse majority:',decision)


def export():
    for table in ('models','contrasts'):
        rows=[]
        for tag in ('original','other'):
            for key,c in D[tag][table].items():
                for ch,cols in c.items():
                    row=dict(clock=tag,model=key,channel=ch)
                    for k,v in cols.items():
                        if isinstance(v,list):
                            for suf,val in zip(('','_lo','_hi'),v):row[k+suf]=format(val,'.12g')
                        else:row[k]=v
                    rows.append(row)
        names=dict.fromkeys(k for row in rows for k in row)
        with (root/(table+'.csv')).open('w',encoding='utf8',newline='') as fh:
            writer=csv.DictWriter(fh,fieldnames=names,lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    reconcile()
    if '--export' in sys.argv:export()
