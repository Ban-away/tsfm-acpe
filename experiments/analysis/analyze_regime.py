# -*- coding: utf-8 -*-
"""阶段1：统计跨工况窗口比例 + 评估影响程度。"""
import numpy as np, sys, io, os, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load
from tsfm_acpe.data.windowing import window_ends

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
cfg = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

W = 60
tu = [2,5,10,16,18]
TEST = [11,14,15,20]

def analyze_windows(units, label):
    total = 0
    cross_regime = 0
    stds = []
    
    for u in units:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, 60)
        
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:  # 健康段
                window_regime = Wm[t-W+1:t+1]  # (W, 4)
                # 计算窗口内4维工况的标准差
                regime_std = window_regime.std(axis=0).mean()  # 平均标准差
                stds.append(regime_std)
                total += 1
                
                # 阈值判断：std > 0.3认为是跨工况
                if regime_std > 0.3:
                    cross_regime += 1
    
    stds = np.array(stds)
    print(f"\n=== {label} ===")
    print(f"  总窗口数: {total}")
    print(f"  跨工况窗口(std>0.3): {cross_regime} ({cross_regime/total*100:.1f}%)")
    print(f"  工况std分布: mean={stds.mean():.3f}, median={np.median(stds):.3f}, max={stds.max():.3f}")
    print(f"  std百分位: P25={np.percentile(stds,25):.3f}, P50={np.percentile(stds,50):.3f}, P75={np.percentile(stds,75):.3f}, P95={np.percentile(stds,95):.3f}")
    
    # 不同阈值下的跨工况比例
    for thr in [0.1, 0.2, 0.3, 0.5, 1.0]:
        cnt = (stds > thr).sum()
        print(f"  std>{thr}: {cnt} ({cnt/total*100:.1f}%)")
    
    return total, cross_regime, stds

# 训练机组
train_total, train_cross, train_stds = analyze_windows(tu, "训练机组(健康段)")

# 测试机组（全段）
test_total = 0
test_cross = 0
test_stds = []
for u in TEST:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, 60) if t >= W])
    
    for t in wt:
        window_regime = Wm[t-W+1:t+1]
        regime_std = window_regime.std(axis=0).mean()
        test_stds.append(regime_std)
        test_total += 1
        if regime_std > 0.3:
            test_cross += 1

test_stds = np.array(test_stds)
print(f"\n=== 测试机组(全段) ===")
print(f"  总窗口数: {test_total}")
print(f"  跨工况窗口(std>0.3): {test_cross} ({test_cross/test_total*100:.1f}%)")
print(f"  工况std分布: mean={test_stds.mean():.3f}, median={np.median(test_stds):.3f}, max={test_stds.max():.3f}")

# 工况变化点统计
print(f"\n=== 工况变化点统计 ===")
for u in tu + TEST:
    ud = adapter.load_unit(u)
    Wm = ud["W"]
    diffs = np.linalg.norm(np.diff(Wm, axis=0), axis=1)
    diff_normalized = diffs / (diffs.std() + 1e-8)
    change_points = np.where(diff_normalized > 3.0)[0]  # 3sigma
    print(f"  u{u}: {len(Wm)}步, {len(change_points)}个变化点, 平均每{len(Wm)//max(1,len(change_points))}步一个变化点")

print(f"\n=== 结论 ===")
cross_pct = train_cross / train_total * 100
if cross_pct > 10:
    print(f"  跨工况窗口占{cross_pct:.1f}%，影响显著，值得做工况分割")
elif cross_pct > 3:
    print(f"  跨工况窗口占{cross_pct:.1f}%，影响中等，可以尝试分割")
else:
    print(f"  跨工况窗口占{cross_pct:.1f}%，影响较小，分割收益有限")
