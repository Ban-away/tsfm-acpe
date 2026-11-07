# -*- coding: utf-8 -*-
"""正确的工况分析：归一化+聚类识别工况模式+验证变化点。
"""
import numpy as np, sys, io, os, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load
from tsfm_acpe.data.windowing import window_ends
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
cfg = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

tu = [2,5,10,16,18]
TEST = [11,14,15,20]
W = 60

# 1. 收集所有工况数据
all_regime = []
for u in tu + TEST:
    ud = adapter.load_unit(u)
    Wm = ud["W"]  # (T, 4)
    all_regime.append(Wm)
all_regime = np.concatenate(all_regime)  # (total_T, 4)
print(f"总工况数据: {all_regime.shape}")
print(f"原始范围: alt=[{all_regime[:,0].min():.0f},{all_regime[:,0].max():.0f}] "
      f"Mach=[{all_regime[:,1].min():.2f},{all_regime[:,1].max():.2f}] "
      f"TRA=[{all_regime[:,2].min():.0f},{all_regime[:,2].max():.0f}] "
      f"T2=[{all_regime[:,3].min():.1f},{all_regime[:,3].max():.1f}]")

# 2. 归一化
scaler = StandardScaler()
regime_norm = scaler.fit_transform(all_regime)
print(f"\n归一化后: mean={regime_norm.mean(axis=0)}, std={regime_norm.std(axis=0)}")

# 3. PCA降维可视化
pca = PCA(n_components=2)
regime_pca = pca.fit_transform(regime_norm)
print(f"PCA解释方差: {pca.explained_variance_ratio_}")

# 4. 聚类识别工况模式
for k in [3, 5, 8]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(regime_norm)
    counts = np.bincount(labels)
    print(f"\nK={k}聚类: {counts.tolist()} (占比: {(counts/counts.sum()*100).round(1).tolist()}%)")

# 5. 用K=5聚类作为工况模式
km = KMeans(n_clusters=5, random_state=42, n_init=10)
regime_labels = km.fit_predict(regime_norm)
print(f"\n=== 工况模式(K=5) ===")
for i in range(5):
    mask = regime_labels == i
    center = scaler.inverse_transform(km.cluster_centers_[i:i+1])[0]
    print(f"  模式{i}: {int(mask.sum())}步({float(mask.sum()/len(regime_labels)*100):.1f}%) "
          f"alt={center[0]:.0f} Mach={center[1]:.2f} TRA={center[2]:.0f} T2={center[3]:.1f}")

# 6. 重新计算跨工况窗口比例（用聚类标签）
idx_offset = 0
unit_offsets = {}
for u in tu + TEST:
    ud = adapter.load_unit(u)
    unit_offsets[u] = (idx_offset, idx_offset + len(ud["W"]))
    idx_offset += len(ud["W"])

print(f"\n=== 跨工况窗口分析（基于聚类标签）===")
for threshold_name, threshold_desc in [("strict", "窗口内>1个工况模式"), 
                                        ("loose", "窗口内>2个工况模式")]:
    for units, label in [(tu, "训练(健康段)"), (TEST, "测试(全段)")]:
        total = 0; cross = 0
        for u in units:
            start, end = unit_offsets[u]
            u_labels = regime_labels[start:end]
            ud = adapter.load_unit(u)
            X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
            wt = window_ends(X.shape[0], W, 1, 60)
            for t in wt:
                if units == tu and not (t+1 < len(cyc) and cyc[t+1] < 3):
                    continue
                window_labels = u_labels[t-W+1:t+1]
                n_modes = len(np.unique(window_labels))
                total += 1
                if threshold_name == "strict" and n_modes > 1:
                    cross += 1
                elif threshold_name == "loose" and n_modes > 2:
                    cross += 1
        pct = float(cross / total * 100) if total > 0 else 0
        print(f"  {label} {threshold_desc}: {cross}/{total} ({pct:.1f}%)")

# 7. 工况变化点检测（归一化后）
print(f"\n=== 工况变化点检测（归一化后）===")
for u in tu[:3]:  # 只看前3个训练机组
    start, end = unit_offsets[u]
    u_regime = regime_norm[start:end]
    u_labels = regime_labels[start:end]
    
    # 方法1：聚类标签变化
    label_changes = np.where(np.diff(u_labels) != 0)[0]
    
    # 方法2：归一化后的diff
    diffs_norm = np.linalg.norm(np.diff(u_regime, axis=0), axis=1)
    threshold_3sigma = diffs_norm.mean() + 3 * diffs_norm.std()
    diff_changes = np.where(diffs_norm > threshold_3sigma)[0]
    
    print(f"  u{u}: {len(u_regime)}步, 聚类变化点={len(label_changes)}个(每{len(u_regime)//max(1,len(label_changes))}步), "
          f"3sigma变化点={len(diff_changes)}个(每{len(u_regime)//max(1,len(diff_changes))}步)")

# 8. 验证：检查几个具体的"跨工况"窗口
print(f"\n=== 具体窗口验证 ===")
ud = adapter.load_unit(2)
X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
start, end = unit_offsets[2]
u_labels = regime_labels[start:end]
wt = window_ends(X.shape[0], W, 1, 60)

checked = 0
for t in wt:
    if not (t+1 < len(cyc) and cyc[t+1] < 3):
        continue
    window_labels = u_labels[t-W+1:t+1]
    n_modes = len(np.unique(window_labels))
    if n_modes > 1 and checked < 5:
        window_regime = Wm[t-W+1:t+1]
        print(f"\n  窗口t={t}: {n_modes}个工况模式")
        for m in np.unique(window_labels):
            mask = window_labels == m
            r = window_regime[mask]
            center = scaler.inverse_transform(km.cluster_centers_[m:m+1])[0]
            print(f"    模式{m}: {mask.sum()}步, 中心 alt={center[0]:.0f} Mach={center[1]:.2f} TRA={center[2]:.0f}")
            print(f"           实际 alt=[{r[:,0].min():.0f},{r[:,0].max():.0f}] Mach=[{r[:,1].min():.2f},{r[:,1].max():.2f}]")
        checked += 1

print(f"\n=== 结论 ===")
print("如果跨工况比例<30%，影响中等，可以做分割实验")
print("如果跨工况比例<10%，影响较小，分割收益有限")
print("需要用归一化后的数据重新评估")
