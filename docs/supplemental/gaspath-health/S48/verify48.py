"""No private inputs required. Validate tables, S47 consistency, and locked intersection tests."""
import csv,math,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def read(k):
    with (D/(k+".csv")).open(encoding="utf-8",newline="") as f:
        r=csv.DictReader(f)
        assert len(r.fieldnames)==len(set(r.fieldnames))
        data=list(r)
        for t in data:
            assert None not in t and all(t.values())
            for j,v in t.items():
                if j not in ("clock","method","condition","control","model"):
                    assert math.isfinite(float(v))
        return data
def close(a,b,tol=2.e-10):
    assert abs(float(a)-float(b))<tol,(a,b)
def indexed(k,name,n):
    r=read(k)
    by={(x["clock"],x["condition"],x[name]):x for x in r}
    assert len(r)==len(by)==n
    return by
def passed(r):
    return float(r["reduction"])>=.03 and float(r["hi"])<0
def main():
    assert hashlib.sha256((D/"protocol.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="2112c889a41509710b013694790af905f5c03147acc28de437c2c13d16e7bdaa"
    order=indexed("order","method",120)
    vs=indexed("remaining","control",114)
    inter=indexed("interaction","control",114)
    for k,n in (("reference",19),("audit",58)):
        z=read(k)
        assert len(z)==6 and max(float(t["max_error"]) for t in z)<1.e-8
        assert all(int(t["checks" if k=="audit" else "contrasts"])==n for t in z)
    rows=read("forward")
    assert len(rows)==len({(r["clock"],r["model"]) for r in rows})==20
    for r in rows:
        assert int(r["probes"])==19 and 0<int(r["changed"])<=int(r["windows"])
        assert max(float(r[k]) for k in ["original_error","solo_error","batch_error"])<.003
    rep=read("replay")
    assert len(rep)==22 and max(max(abs(float(t[k])) for k in ("intact_error","displacement_error")) for t in rep)<1.e-7
    paths=read("path")
    assert len(paths)==6
    for r in paths:
        assert float(r["abs_loss_change"])<=float(r["combined"])+1.e-10
        assert float(r["combined"])<=float(r["fine_weighted"])+float(r["coarse_weighted"])+1.e-10
    fam=("rand","tcn","gru")
    reps=[f+str(s) for f in fam for s in (42,123,789)]
    nets=[f+"_"+m for f in fam for m in ("mean","ensemble")]
    controls=["common","history","last","tail"]+nets
    pre="parallel_pre"
    results=[]
    for tag,n,w,m in (("original",17708,533,30),("other",17652,504,29)):
        for c in ("first96","active480","all480"):
            def row(d,key):
                r=d[tag,c,key]
                assert int(r["windows"])==(w if c=="active480" else n)
                assert int(r["groups"])==(m if c=="active480" else 30)
                assert float(r["lo"])<=float(r["hi"])
                return r
            p=row(order,pre)
            for key in [pre]+controls+reps:
                x=row(order,key)
                close(x["delta"],float(x["intact"])-float(x["swapped"]))
                close(x["reduction"],1-float(x["intact"])/float(x["swapped"]))
                if key==pre:continue
                if key in ("common","last","tail"):close(x["delta"],0)
                a=row(vs,key)
                i=row(inter,key)
                close(a["pretrained"],p["swapped"])
                close(a["alternative"],x["swapped"])
                close(a["delta"],float(p["swapped"])-float(x["swapped"]))
                close(a["reduction"],1-float(p["swapped"])/float(x["swapped"]))
                close(i["delta"],float(p["delta"])-float(x["delta"]))
            for f in fam:
                for k in ("intact","swapped"):
                    close(row(order,f+"_mean")[k],sum(float(row(order,f+str(s))[k]) for s in (42,123,789))/3)
            extra=sum(float(row(inter,k)["hi"])<0 for k in nets)
            iseed=sum(float(row(inter,k)["delta"])<0 for k in reps)
            ok=sum(passed(row(vs,k)) for k in controls)
            seed=sum(float(row(vs,k)["delta"])<0 for k in reps)
            print(tag,c,"original vs swapped",round(100*float(p["reduction"]),5),p["lo"],p["hi"],
                  "interactions/6",extra,"paired seeds/9",iseed,"retained/10",ok,"seeds/9",seed)
            if c!="all480":results.append([passed(p),extra==6 and iseed==9,ok==10 and seed==9])
    print("all four conditions: order effect, specificity, residual advantage",
          [all(t[j] for t in results) for j in range(3)])
if __name__=="__main__":main()
