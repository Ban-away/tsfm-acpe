# -*- coding: utf-8 -*-
"""
零训练简单残差基线 + 簇自举CI。
不需要GPU，不需要Chronos-2。
"""
import numpy as np, pandas as pd, json, os, sys, io, glob
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RESULTS_DIR = "/root/autodl-tmp/logs_results"

# === 1. 简单残差基线（per-condition中位数 + 3*MAD）===
print("=== 简单残差基线（零训练）===\n")

def simple_residual_detect(X_train, y_train, X_test, y_test):
    """per-sensor中位数 + 3*MAD残差检测。"""
    # 正常段统计
    normal_mask = y_train == 0
    X_normal = X_train[normal_mask]
    
    # per-sensor median + MAD
    medians = np.median(X_normal, axis=0)
    mads = np.median(np.abs(X_normal - medians), axis=0) + 1e-6
    
    # 残差分数 = max |x - median| / MAD over sensors
    residuals = np.abs(X_test - medians) / mads  # (n, n_sensors)
    scores = residuals.max(axis=1)  # (n,) — 取最大传感器残差
    
    # P99阈值（验证集正常段）
    val_normal = scores[y_test == 0]
    thr = np.percentile(val_normal, 99)
    
    pred = (scores > thr).astype(int)
    
    if len(np.unique(y_test)) > 1:
        pr_auc = average_precision_score(y_test, scores)
        auc = roc_auc_score(y_test, scores)
    else:
        pr_auc = auc = 0
    
    f1 = f1_score(y_test, pred, zero_division=0)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    fpr = float(np.mean(scores[y_test == 0] > thr)) if (y_test == 0).sum() > 0 else 0
    
    return {"pr_auc": pr_auc, "auc": auc, "f1": f1, "precision": prec, "recall": rec, "fpr": fpr}

# 加载E-CROSS数据（用e_cross_v2.py的loaders）
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, "/root/autodl-tmp/code/experiments/supplement")

# 直接从JSON读取已有数据的窗口信息，重新加载数据
import importlib.util
spec = importlib.util.spec_from_file_location("e_cross", "/root/autodl-tmp/code/experiments/supplement/e_cross_v2.py")
e_cross = importlib.util.module_from_spec(spec)

# 需要mock一些依赖
import types
# 创建一个简单的mock来避免加载torch
class MockTorch:
    class nn:
        class Module: pass
        class Linear: pass
    class float32: pass
    class no_grad:
        def __enter__(self): pass
        def __exit__(self,*a): pass
    class tensor: pass
    class zeros: pass
    class long: pass
    class device: pass
    @staticmethod
    def manual_seed(x): pass
    @staticmethod
    def cuda(): pass

# 不能mock torch，因为e_cross_v2.py在顶部就import torch
# 改为直接手动加载各数据集

def load_skab_data():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
    dfs = [pd.read_csv(f, sep=";") for f in csvs]
    df = pd.concat(dfs, ignore_index=True)
    exclude = ["datetime", "anomaly", "changepoint"]
    sensor_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ["float64", "int64", "float32"]]
    X = df[sensor_cols].values.astype(np.float32)
    X = np.nan_to_num(X)
    labels = df["anomaly"].fillna(0).astype(int).values
    return X, labels

def load_hai_data():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-22.04/test*.csv"))
    dfs = [pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in csvs]
    df = pd.concat(dfs, ignore_index=True)
    exclude = ["time", "timestamp", "date", "label", "attack", "P1", "P2"]
    sensor_cols = [c for c in df.columns if c.lower() not in exclude and df[c].dtype in ["float64", "int64", "float32"]]
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    if len(sensor_cols) > 14:
        variances = np.var(X_all, axis=0)
        top_idx = np.argsort(variances)[-14:]
        X = X_all[:, top_idx]
    else:
        X = X_all
    labels = (df["Attack"] > 0).astype(int).values if "Attack" in df.columns else np.zeros(len(X))
    return X, labels

# 运行简单残差基线
baselines = {}

for ds_name, load_fn in [("skab", load_skab_data), ("hai", load_hai_data)]:
    print(f"--- {ds_name} ---")
    try:
        X, labels = load_fn()
        n = len(X)
        # 分割：前70%训练，后30%测试
        split = int(n * 0.7)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = labels[:split], labels[split:]
        
        print(f"  数据: {X.shape}, train={split}, test={n-split}, p_test={y_test.mean():.2%}")
        
        result = simple_residual_detect(X_train, y_train, X_test, y_test)
        baselines[ds_name] = result
        
        p = y_test.mean()
        trivial_f1 = 2 * p / (1 + p) if p > 0 else 0
        
        print(f"  简单残差: PR-AUC={result['pr_auc']:.4f} F1={result['f1']:.4f} R={result['recall']:.4f} P={result['precision']:.4f} FPR={result['fpr']:.4f}")
        print(f"  平凡F1={trivial_f1:.4f} 随机PR-AUC={p:.4f}")
        print(f"  vs Chronos-FRD: 见已有结果")
        
    except Exception as e:
        print(f"  ERROR: {e}")
    print()

# === 2. 簇自举CI（E3四臂）===
print("=== 簇自举CI（E3）===\n")

ts5 = json.load(open(os.path.join(RESULTS_DIR, "ts5_protocol_review.json")))

for arm in ["A", "B", "C", "D"]:
    if arm not in ts5:
        continue
    rs = ts5[arm]
    pr_aucs = [r["pr_auc"] for r in rs]
    f1s = [r["f1_p99"] for r in rs]
    
    # 种子级自举（样本量小时用种子作为簇）
    n_boot = 2000
    boot_pr = []
    boot_f1 = []
    n = len(pr_aucs)
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        boot_pr.append(np.mean([pr_aucs[i] for i in idx]))
        boot_f1.append(np.mean([f1s[i] for i in idx]))
    
    ci_pr = (np.percentile(boot_pr, 2.5), np.percentile(boot_pr, 97.5))
    ci_f1 = (np.percentile(boot_f1, 2.5), np.percentile(boot_f1, 97.5))
    
    print(f"Arm {arm} (n={n}): PR-AUC={np.mean(pr_aucs):.4f} CI=[{ci_pr[0]:.4f}, {ci_pr[1]:.4f}] | F1@1%={np.mean(f1s):.4f} CI=[{ci_f1[0]:.4f}, {ci_f1[1]:.4f}]")

# 保存
out = {"baselines": baselines, "timestamp": "2026-11-08"}
with open(os.path.join(RESULTS_DIR, "simple_baselines.json"), "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\n保存: {RESULTS_DIR}/simple_baselines.json")
