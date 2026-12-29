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
    assert hashlib.sha256((D/"protocol.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="ab1d681774b7e12f9453d66a4b04af94f04aa9e2d9a8dcb5bfc13c0ddfdfa28b"
    fits=read("fit",4)
    expected={"parallel_pre","rand42","rand123","rand789"}
    assert {u["model"] for u in fits}==expected
    for u in fits:
        assert int(u["fit_windows"])==8719 and int(u["segments"])==27 and int(u["heads"])>0
        assert float(u["weighting_error"])<1e-7 and float(u["sum_error"])<1e-5
    forward=read("forward",8)
    assert {(u["model"],u["clock"]) for u in forward}=={(m,c) for m in expected for c in ("original","other")}
    assert len({(r["clock"],r["model"]) for r in forward})==8
    for r in forward:
        assert int(r["windows"])==(17897 if r["clock"]=="original" else 17840)
        assert int(r["probes"])==19
        assert max(float(r[k]) for k in ("native_error","replay_error","product_error","batch_error"))<.003
        assert max(float(r[k]) for k in ("dynamic_error","fixed_error"))<1e-7
    paired=read("cache",8)
    assert {(u["model"],u["clock"]) for u in paired}=={(m,c) for m in expected for c in ("original","other")}
    for u in paired:
        assert int(u["windows"])==(17708 if u["clock"]=="original" else 17652)
        for key in ("fine","coarse"):
            assert 0<int(u[key+"_changed"])<=int(u["windows"]) and float(u[key+"_max_abs"])>0
    for key,n in (("reference",19),("audit",61)):
        for check in read(key,12):
            assert int(check["checks"])==n and float(check["max_error"])<1e-8
    timing=index("time",72,"method")
    interaction=index("interaction",60,"control")
    dynamic=index("dynamic",228,"control")
    fixed=index("fixed",228,"control")
    path=index("path",144,"path","channel")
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
            for source in ("fine","coarse","readout"):
                both=path[tag,c,source,"joint"]
                for label in ("T","F","delta"):
                    close(both[label],sum(float(path[tag,c,source,k][label]) for k in ("speed","pressure","temp"))/3)
                if source=="readout":
                    for label in ("T","F","delta","lo","hi","lower"):close(both[label],y[label])
            n=sum(float(at(interaction,"rand_"+k)["hi"])<0 for k in ("mean","ensemble"))
            ns=sum(float(at(interaction,"rand"+s)["delta"])<0 for s in ("42","123","789"))
            print(tag,c,"T vs F",round(float(y["reduction"])*100,5),y["lo"],y["hi"],
                  "interaction",n,ns,"T and F vs controls and seeds",bounds(dynamic),bounds(fixed))
            if c in ("first96","active480"):
                verdict.append([passed(y),n==2 and ns==3,bounds(dynamic)==(10,9),bounds(fixed)==(10,9)])
    assert len(verdict)==4
    print("Four-condition intersection, dynamic gain / specificity / T advantage / F advantage",
          [all(v[j] for v in verdict) for j in range(4)])
if __name__=="__main__":main()
