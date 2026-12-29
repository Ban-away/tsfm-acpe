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
    t={(r["clock"],r["condition"],*(r[k] for k in by)):r for r in read(key,n)}
    assert len(t)==n
    return t
def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-9),(x,y)
def passed(x):
    return float(x["reduction"])>=.03 and float(x["hi"])<0
def verify(r,l,h):
    close(float(r[l])-float(r[h]),r["delta"])
    close(1-float(r[l])/float(r[h]),r["reduction"])
    assert float(r["lo"])<=float(r["hi"]) and 0<=int(r["lower"])<=int(r["groups"])
def main():
    assert hashlib.sha256((D/"protocol.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="4d05cc82e50944675f99197389ed93ac75fb26709ef899d9a01c531bb1bc401b"
    forward=read("forward",8)
    assert len({(r["clock"],r["model"]) for r in forward})==8
    for r in forward:
        assert int(r["windows"])==(17897 if r["clock"]=="original" else 17840)
        assert int(r["probes"])==19 and float(r["cross_error"])==0
        assert max(float(r[k]) for k in ("old_error","native_error","batch_error"))<.003
        assert max(float(r[k]) for k in ("read_error","shift_error"))<1e-7
    for key,n in (("reference",19),("audit",61)):
        for t in read(key,12):
            assert int(t["checks"])==n and float(t["max_error"])<1e-8
    group=index("group",72,"method")
    interaction=index("interaction",60,"control")
    g=index("grouped",228,"control")
    t=index("isolated",228,"control")
    path=index("path",144,"path","channel")
    pre="parallel_pre"
    families=("rand","tcn","gru")
    reps=[f+str(seed) for f in families for seed in [42,123,789]]
    controls=["common","history","last","tail"]+[f+"_"+m for f in families for m in ("mean","ensemble")]
    verdict=[]
    for tag in ("original","other"):
        for c in ("first96","active480","all480","up480","down480","short480"):
            y=group[tag,c,pre]
            verify(y,"G","T")
            def at(tab,k):
                r=tab[tag,c,k]
                assert (r["windows"],r["groups"])==(y["windows"],y["groups"])
                return r
            def bounds(tab):
                return sum(passed(at(tab,k)) for k in controls),sum(float(at(tab,k)["delta"])<0 for k in reps)
            for k in controls+reps:
                a=at(g,k)
                b=at(t,k)
                for row,label in ((a,"G"),(b,"T")):
                    verify(row,"pretrained","baseline")
                    close(row["pretrained"],y[label])
                if k.startswith("rand"):
                    z=at(group,k)
                    verify(z,"G","T")
                    close(z["G"],a["baseline"])
                    close(z["T"],b["baseline"])
                    close(at(interaction,k)["delta"],float(y["delta"])-float(z["delta"]))
                else:close(a["baseline"],b["baseline"])
            for table in (g,t):
                for family in families:
                    close(at(table,family+"_mean")["baseline"],
                          sum(float(at(table,k)["baseline"]) for k in reps if k.startswith(family))/3)
            for source in ("fine","coarse","readout"):
                both=path[tag,c,source,"joint"]
                for label in ("G","T","delta"):
                    close(both[label],sum(float(path[tag,c,source,k][label]) for k in ("speed","pressure","temp"))/3)
                if source=="readout":
                    for label in ("G","T","delta","lo","hi","lower"):close(both[label],y[label])
            n=sum(float(at(interaction,"rand_"+k)["hi"])<0 for k in ("mean","ensemble"))
            ns=sum(float(at(interaction,"rand"+s)["delta"])<0 for s in ("42","123","789"))
            print(tag,c,"G vs T",round(float(y["reduction"])*100,5),y["lo"],y["hi"],
                  "interaction",n,ns,"G and T vs controls and seeds",bounds(g),bounds(t))
            if c in ("first96","active480"):
                verdict.append([passed(y),n==2 and ns==3,bounds(g)==(10,9),bounds(t)==(10,9)])
    assert len(verdict)==4
    print("Four-condition intersection, group gain / specificity / G advantage / T advantage",
          [all(v[j] for v in verdict) for j in range(4)])
if __name__=="__main__":main()
