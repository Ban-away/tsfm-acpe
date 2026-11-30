import numpy as np
RES = "/root/autodl-tmp/code/runs/full_validation"
d = np.load(f"{RES}/p0_unified_diag_skab_s42.npz", allow_pickle=True)
sq = d["sq_channel"]; y = d["y"]; sensors = [str(s) for s in d["sensors"]]
ch_thr = np.percentile(sq[~y], 99, axis=0)
high = sq > ch_thr  # (n_win, 7)
def run_lengths(col):
    rl = []; c = 0
    for v in col:
        if v: c += 1
        elif c > 0: rl.append(c); c = 0
    if c > 0: rl.append(c)
    return rl
print("=== V4 逐通道高误差持续长度(连续窗数) ===")
print("通道 | 健康区run长度分布 | 故障区run长度分布")
# 按场景分段(units)分析, 简化: 用y标记故障窗
for c, s in enumerate(sensors):
    col = high[:, c]
    # 故障区高误差run
    fault_runs = run_lengths(col & y)
    health_runs = run_lengths(col & ~y)
    fr = np.mean(fault_runs) if fault_runs else 0
    hr = np.mean(health_runs) if health_runs else 0
    fmax = max(fault_runs) if fault_runs else 0
    hmax = max(health_runs) if health_runs else 0
    print(f"{s}: 故障区run均值{fr:.1f}/最长{fmax} (n{len(fault_runs)}) | 健康区run均值{hr:.1f}/最长{hmax} (n{len(health_runs)})")
print("\n=== 判据可行性: 同通道持续>=k窗 区分故障vs健康glitch ===")
for k in [2, 3, 5]:
    # 逐通道持续k窗高误差 -> 故障判据
    persist = np.zeros(len(y), bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): persist[i:i+k] = True
    rec = persist[y].mean(); fpr = persist[~y].mean()
    print(f"同通道持续>={k}窗: 故障召回={rec:.3f} 健康误报率={fpr:.3f}")
