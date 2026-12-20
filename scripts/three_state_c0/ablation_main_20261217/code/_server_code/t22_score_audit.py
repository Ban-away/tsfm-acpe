"""Read-only T22 audit. Pass aligned 1-D arrays for one target and one seed.
Use independent source P99 and target dev/test rosters. Import audit() in runner.
val_y must be the v2 anomaly labels of the exact calibration windows.
"""
import numpy as np

def audit(scores, y, units, wt, val_scores, val_y, val_units, val_wt,
          dev_ids, test_ids, source_p99, frozen_eval, calibrated_eval):
    def require(ok, msg):
        if not ok:
            raise ValueError(msg)
    def validate(score, label, unit, end):
        s, l, u, t = map(np.asarray, (score,label,unit,end))
        require(s.ndim == 1 and s.size and s.shape == l.shape == u.shape == t.shape, "shape")
        require(np.isfinite(s).all() and np.isin(l,[0,1]).all(), "scores/labels")
        require(len(set(zip(u.tolist(), t.tolist()))) == s.size, "duplicate window")
        return s, l.astype(bool), set(u.tolist())
    s, l, test = validate(scores,y,units,wt)
    v, vl, cal = validate(val_scores,val_y,val_units,val_wt)
    require(not set(dev_ids) & set(test_ids), "rosters overlap")
    require(test == set(test_ids) and cal <= set(dev_ids) and not test & cal, "split")
    require(not vl.any(), "nonhealthy calibration")
    require(np.isfinite(source_p99), "source threshold")
    for record, threshold in [(frozen_eval,source_p99),
                              (calibrated_eval,np.percentile(v,99,method="linear"))]:
        require(np.isclose(record["threshold_p99"],threshold,rtol=1e-10,atol=0), "wrong P99")
        pred = s > threshold
        for key, mask in zip(("TP","FP","TN","FN"),(pred&l,pred&~l,~pred&~l,~pred&l)):
            require(record["confusion"][key] == int(mask.sum()), "wrong "+key)
    return True

if __name__ == "__main__":
    f = dict(threshold_p99=2, confusion=dict(TP=1,FP=0,TN=1,FN=1))
    c = dict(threshold_p99=1, confusion=dict(TP=2,FP=0,TN=1,FN=0))
    args = [[1,2,3],[0,1,1],[9]*3,[60,120,180],[1,1],[0,0],[2,2],[60,120],[2],[9],2,f,c]
    audit(*args)
    for i,bad in [(11,c),(6,[9,9]),(5,[0,1]),(3,[60,60,180]),(11,dict(f,confusion=c["confusion"]))]:
        case=args.copy()
        case[i]=bad
        try:
            audit(*case)
        except ValueError:
            continue
        raise RuntimeError("missed invalid case")
    print("PASS valid + 5 negative controls")


