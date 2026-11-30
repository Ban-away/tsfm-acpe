import numpy as np
RES = "/root/autodl-tmp/code/runs/full_validation"
def load(tag):
    d = np.load(f"{RES}/p0_unified_{tag}.npz", allow_pickle=True)
    return d["sq_channel"], d["y"], [str(s) for s in d["sensors"]]
def persist_mask(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m
def spatial_mask(high, nch):
    return high.sum(axis=1) >= nch
for tag, name in [("diag_skab_s42", "SKAB(传感器故障)"), ("diag_fdi_s42", "FDI(部件故障)")]:
    sq, y, sensors = load(tag)
    ch_thr = np.percentile(sq[~y], 99, axis=0)
    high = sq > ch_thr
    print(f"\n=== {name} 总窗{len(y)} 故障{y.sum()} 健康{(~y).sum()} ===")
    criteria = {
        "持续性>=2窗": persist_mask(high, 2),
        "空间>=2通道": spatial_mask(high, 2),
        "空间>=3通道": spatial_mask(high, 3),
        "组合:持续2 OR 空间2": persist_mask(high, 2) | spatial_mask(high, 2),
        "组合:持续2 OR 空间3": persist_mask(high, 2) | spatial_mask(high, 3),
    }
    for cn, m in criteria.items():
        rec = m[y].mean() if y.sum() else 0
        fpr = m[~y].mean() if (~y).sum() else 0
        prec = (m & y).sum() / m.sum() if m.sum() else 0
        print(f"{cn}: 召回{rec:.3f} 误报率{fpr:.3f} 精确率{prec:.3f}")
