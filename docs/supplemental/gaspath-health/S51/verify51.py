"""Local no-data checks, including pass/fail rules fixed before the GPU work."""
from pathlib import Path
import csv,math,hashlib
D=Path(__file__).resolve().parent
def read(key,n):
    with (D/(key+".csv")).open(encoding="utf8",newline="") as f:
        rows=csv.DictReader(f)
        assert len(set(rows.fieldnames))==len(rows.fieldnames)
        data=list(rows)
        assert len(data)==n
        for row in data:
            assert None not in row and all(row.values())
            for k,v in row.items():
                if k not in {"clock","condition","method","control","path","channel","model"}:
                    assert math.isfinite(float(v))
    return data
def index(key,n,*by):
    entries={(r["clock"],r["condition"],*(r[k] for k in by)):r for r in read(key,n)}
    assert len(entries)==n
    return entries
def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-9),(x,y)
def passed(x):
    return float(x["reduction"])>=.03 and float(x["hi"])<0
def verify(r,l,h):
    close(float(r[l])-float(r[h]),r["delta"])
    close(1-float(r[l])/float(r[h]),r["reduction"])
    assert float(r["lo"])<=float(r["hi"]) and 0<=int(r["lower"])<=int(r["groups"])
def main():
    assert hashlib.sha256((D/"protocol.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="8773c6ab879c5947d839bdad6b2e9972976375b54e4f77ba33c7d720d80dc233"
    split=read('split',4)
    target=[1964,3397,1702,1656]
    groups=[7,7,6,7]
    expected={'parallel_pre','rand42','rand123','rand789'}
    assert [int(z['fold']) for z in split]==list(range(4))
    def partition(r):
        k=int(r['fold'])
        assert (int(r['target_windows']),int(r['source_windows']))==(target[k],8719-target[k])
        assert (int(r['target_groups']),int(r['source_groups']))==(groups[k],27-groups[k])
    for r in split:
        partition(r)
        assert int(r['overlap'])==0 and float(r['map_error'])<1e-8 and float(r['driver_error'])<.001
    inner=read('nested',12)
    assert {(int(r['outer']),int(r['inner'])) for r in inner}=={(i,j) for i in range(4) for j in range(4) if i!=j}
    for r in inner:
        assert int(r['map_groups'])==14 and int(r['map_windows'])>0
        assert int(r['outer_overlap'])==int(r['inner_overlap'])==0
        assert int(r['target_windows'])==target[int(r['outer'])]
        assert int(r['source_windows'])==target[int(r['inner'])]
    fwd=read('forward',16)
    assert {(r['model'],int(r['fold'])) for r in fwd}=={(m,k) for m in expected for k in range(4)}
    for r in fwd:
        partition(r)
        assert int(r['heads'])==12 and int(r['probes'])==19
        assert float(r['weighting_error'])<1e-7 and float(r['row_error'])<1e-5
        assert max(float(r[k]) for k in ('native_error','product_error','batch_error'))<.003
    fits=read('fit',4)
    assert {r['model'] for r in fits}==expected
    for r in fits:
        assert int(r['windows'])==8719 and int(r['segments'])==27 and int(r['columns'])==47
        assert int(r['min_uses'])==int(r['max_uses'])==1
        assert max(float(r[k]) for k in ('prior_error','T_error','F_error'))<1e-7
    for key,n in (('reference',53),('audit',65)):
        rows=read(key,12)
        assert len({(r['clock'],r['condition']) for r in rows})==12
        for r in rows:
            assert int(r['checks'])==n and float(r['max_error'])<1e-8
            if key=='audit':assert float(r['replay_error'])<1e-7
    timing=index("time",72,"method")
    interaction=index("interaction",60,"control")
    dynamic=index("dynamic",228,"control")
    fixed=index("fixed",228,"control")
    path=index("path",48,"channel")
    gap=index("gap",48,"channel")
    adapt=index("adapt",96,"channel","method")
    pre="parallel_pre"
    families=("rand","tcn","gru")
    reps=[f+str(seed) for f in families for seed in [42,123,789]]
    controls=["common","history","last","tail"]+[f+"_"+m for f in families for m in ("mean","ensemble")]
    verdict=[]
    for tag in ("original","other"):
        for c in ("first96","active480","all480","up480","down480","short480"):
            y=timing[tag,c,pre]
            verify(y,"T","F")
            def at(tab,k):
                r=tab[tag,c,k]
                assert (r["windows"],r["groups"])==(y["windows"],y["groups"])
                return r
            def bounds(tab):
                return sum(passed(at(tab,k)) for k in controls),sum(float(at(tab,k)["delta"])<0 for k in reps)
            for k in controls+reps:
                a=at(dynamic,k)
                b=at(fixed,k)
                for row,label in ((a,"T"),(b,"F")):
                    verify(row,"pretrained","baseline")
                    close(row["pretrained"],y[label])
                if k.startswith("rand"):
                    z=at(timing,k)
                    verify(z,"T","F")
                    close(z["T"],a["baseline"])
                    close(z["F"],b["baseline"])
                    close(at(interaction,k)["delta"],float(y["delta"])-float(z["delta"]))
                else:close(a["baseline"],b["baseline"])
            for table in (dynamic,fixed):
                for family in families:
                    close(at(table,family+"_mean")["baseline"],
                          sum(float(at(table,k)["baseline"]) for k in reps if k.startswith(family))/3)
            for ch in ("speed","pressure","temp","joint"):
                p=path[tag,c,ch]
                verify(p,"T","F")
                h=gap[tag,c,ch]
                A=adapt[tag,c,ch,"dynamic"]
                B=adapt[tag,c,ch,"fixed"]
                for r,label in ((A,"T"),(B,"F")):
                    verify(r,"matched","inherited")
                    close(r["matched"],p[label])
                close(h["matched_gap"],p["delta"])
                close(h["inherited_gap"],float(A["inherited"])-float(B["inherited"]))
                close(h["delta"],float(A["delta"])-float(B["delta"]))
                if ch=="joint":
                    for label in ("T","F","delta","lo","hi","lower"):close(p[label],y[label])
                    close(p["delta"],sum(float(path[tag,c,j]["delta"]) for j in ("speed","pressure","temp"))/3)
            n=sum(float(at(interaction,"rand_"+k)["hi"])<0 for k in ("mean","ensemble"))
            ns=sum(float(at(interaction,"rand"+s)["delta"])<0 for s in ("42","123","789"))
            print(tag,c,"T vs F",round(float(y["reduction"])*100,5),y["lo"],y["hi"],
                  "interaction",n,ns,"T and F vs controls and seeds",bounds(dynamic),bounds(fixed))
            if c in ("first96","active480"):
                verdict.append([passed(y),n==2 and ns==3,bounds(dynamic)==(10,9),bounds(fixed)==(10,9),float(gap[tag,c,"joint"]["hi"])<0])
    assert len(verdict)==4
    print("Four-condition intersection, dynamic gain / specificity / T advantage / F advantage / shift in gap",
          [all(v[j] for v in verdict) for j in range(5)])
if __name__=="__main__":main()
