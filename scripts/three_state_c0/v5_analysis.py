import numpy as np
RES = "/root/autodl-tmp/code/runs/full_validation"
d = np.load(f"{RES}/p0_unified_diag_fdi_s42.npz", allow_pickle=True)
sq = d["sq_channel"]; y = d["y"]; scores = d["scores"]; sensors = [str(s) for s in d["sensors"]]
print(f"FDI: 总窗{len(y)} 故障窗{y.sum()} 健康窗{(~y).sum()} 通道数{len(sensors)}")
ch_thr = np.percentile(sq[~y], 99, axis=0)
high = sq > ch_thr
n_high = high.sum(axis=1)
thr = np.percentile(scores[~y], 99)
fa = (~y) & (scores >= thr); tp = y & (scores >= thr)
print("\n=== V5-1 故障窗高误差通道数分布 ===")
for name, mask in [("故障检出窗", tp), ("全部故障窗", y), ("全部健康窗", ~y)]:
    if mask.sum() == 0: print(f"{name}: 0窗"); continue
    single = (n_high[mask] == 1).mean(); multi = (n_high[mask] >= 3).mean()
    print(f"{name}: {mask.sum()}窗 单通道{single:.0%} >=3通道{multi:.0%} 均值{n_high[mask].mean():.2f}")
print("\n=== V5-2 逐通道持续性判据 ===")
for k in [2, 3, 5]:
    persist = np.zeros(len(y), bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): persist[i:i+k] = True
    print(f"同通道持续>={k}窗: 故障召回={persist[y].mean():.3f} 健康误报率={persist[~y].mean():.3f}")
print("\n=== V5-3 故障主导通道(故障窗高误差率top5) ===")
fr = high[y].mean(axis=0)
idx = np.argsort(fr)[::-1][:5]
for c in idx:
    print(f"{sensors[c]}: 故障窗高误差率{fr[c]:.2f} 健康窗{high[~y][:,c].mean():.2f}")
print("\n=== 故障通道持续性run ===")
def run_lengths(col):
    rl = []; c = 0
    for v in col:
        if v: c += 1
        elif c > 0: rl.append(c); c = 0
    if c > 0: rl.append(c)
    return rl
for c in idx[:3]:
    frun = run_lengths(high[:, c] & y); hrun = run_lengths(high[:, c] & ~y)
    print(f"{sensors[c]}: 故障区run均值{np.mean(frun) if frun else 0:.1f}/最长{max(frun) if frun else 0} | 健康区run均值{np.mean(hrun) if hrun else 0:.1f}")
