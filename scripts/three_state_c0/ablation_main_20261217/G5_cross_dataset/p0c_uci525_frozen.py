# -*- coding: utf-8 -*-
"""P0-C Part C：UCI525高排放任务冻结历史参照版本（协议运行前固定）。
原协议：CO阈值=全序列P95（含未来信息）；冻结协议：CO阈值=历史期（前60%窗覆盖行）P95，
冻结后评估后续时段；窗标签any（窗内任一点越界）；不输入CO/NOX（AT/AP/AH作工况）。
- 冻结协议下重跑5个CPU基线×3种子（训练健康窗按冻结标签重选）；
- 既有FiLM复评分数按冻结标签重评分（工作点由json recall/fpr重建；描述性，训练健康窗定义差异注明）；
- 受控漂移实验另列（不在本脚本）。
输出 /root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_uci525_frozen/
"""
import os, sys, io, json, glob, importlib.util
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
# stdout包装由g5模块导入时设置（避免双重TextIOWrapper关闭底层buffer）
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_uci525_frozen"
os.makedirs(OUT, exist_ok=True)
LR = "/root/autodl-tmp/logs_results"
spec = importlib.util.spec_from_file_location("g5", f"{LR}/g5_cpu_baselines/g5_cpu_baselines.py")
g5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g5)

files = sorted(glob.glob("/root/autodl-tmp/data/gt_industrial/uci525/gt_201*.csv"))
dfs = [pd.read_csv(f) for f in files]
df = pd.concat(dfs, ignore_index=True)
co = df["CO"].values
n_rows = len(df)
n_win = len(range(59, n_rows, 60))
i1 = int(n_win * 0.60)
hist_rows = 60 * i1
thr_global = float(np.percentile(co, 95))
thr_frozen = float(np.percentile(co[:hist_rows], 95))
labels_global = (co > thr_global).astype(int)
labels_frozen = (co > thr_frozen).astype(int)

def load_frozen():
    cond_cols = ["AT", "AP", "AH"]
    cols = [c for c in df.columns if c not in ["CO", "NOX"] + cond_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]
    groups = {}
    for i, f in enumerate(files):
        n0 = sum(len(d) for d in dfs[:i]); n1 = n0 + len(dfs[i])
        Xg = np.nan_to_num(df[cols].values[n0:n1].astype(np.float32))
        Cg = np.nan_to_num(df[cond_cols].values[n0:n1].astype(np.float32))
        groups[os.path.basename(f)] = (Xg, labels_frozen[n0:n1], Cg)
    return groups, len(cols), 3, "UCI525 no-CO FROZEN-histP95"

# 协议定义
proto = {"task": "UCI525高排放代理（不输入CO/NOX）", "files": [os.path.basename(f) for f in files],
         "n_rows": n_rows, "n_windows": n_win, "W": 60, "STR": 60,
         "split": "temporal_60_15_25（窗级）", "window_label": "any（窗内任一点CO>阈值）",
         "sensors_excluded": ["CO", "NOX", "AT", "AP", "AH（工况）"],
         "original": {"co_threshold": thr_global, "threshold_basis": "全序列P95（含未来，在线监测口径泄漏）",
                      "test_pos": int(labels_global[60 * int(n_win * 0.75):].sum())},
         "frozen": {"co_threshold": thr_frozen, "threshold_basis": f"历史期（前60%窗覆盖行0:{hist_rows}）P95，冻结后评估后续时段",
                    "hist_rows": hist_rows, "i1_windows": i1},
         "note": "冻结版训练/验证健康窗按冻结标签重选；FiLM既有分数仅重评分（训练健康窗定义差异注明，严格冻结协议FiLM需重训）；受控漂移实验另列"}
# 训练/验证健康窗数对比
def healthy_counts(labels):
    groups = {}
    cond_cols = ["AT", "AP", "AH"]
    cols = [c for c in df.columns if c not in ["CO", "NOX"] + cond_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]
    for i, f in enumerate(files):
        n0 = sum(len(d) for d in dfs[:i]); n1 = n0 + len(dfs[i])
        groups[os.path.basename(f)] = (np.nan_to_num(df[cols].values[n0:n1].astype(np.float32)), labels[n0:n1], None)
    agw = {}
    for gn, (X, y, C) in groups.items():
        ws, ls, cs = g5.build_windows(X, y, C, "any")
        if ws: agw[gn] = (ws, ls, cs)
    tr, va, te, sm = g5.make_split("uci525_noco", agw, 42)
    return len(tr), len(va), len(te), int(sum(it[1] for it in te))
proto["original"]["train_val_test_pos"] = healthy_counts(labels_global)
proto["frozen"]["train_val_test_pos"] = healthy_counts(labels_frozen)
json.dump(proto, open(f"{OUT}/frozen_protocol.json", "w"), indent=1, ensure_ascii=False)
print("thr_global %.4f thr_frozen %.4f" % (thr_global, thr_frozen))
print("original tr/va/te/pos:", proto["original"]["train_val_test_pos"])
print("frozen   tr/va/te/pos:", proto["frozen"]["train_val_test_pos"])

# 冻结协议重跑CPU基线
g5.LOADERS["uci525_noco"] = load_frozen
_orig_note = g5.meta_label_note
g5.meta_label_note = lambda ds: "CO>历史期P95(冻结)伪标签，any窗标签；不输入CO/NOX" if ds == "uci525_noco" else _orig_note(ds)
g5.OUT = OUT
g5.run_dataset("uci525_noco")
g5.summarize()

# FiLM既有分数冻结重评分
def late_labels(y):
    return g5.late_labels(y)
film_rows = []
te_frozen = np.array(proto["frozen"]["train_val_test_pos"])
for s in [42, 123, 456]:
    jp = f"{LR}/clean_uci525_noco_W60_EP300_full_s{s}.json"
    zp = jp.replace(".json", "_residuals.npz")
    j = json.load(open(jp)); z = np.load(zp)
    scores = z["scores"]; y_old = z["y"]
    pr = j["primary"]
    TP = int(round(pr["recall"] * int(y_old.sum())))
    FP = int(round(pr["fpr"] * int((y_old == 0).sum())))
    n = TP + FP
    thr = float(np.sort(scores)[-n]); pred = scores >= thr
    f1_chk = f1_score(y_old, pred, zero_division=0)
    # 冻结测试标签：重建冻结te_w
    groups, nf, nw, name = load_frozen()
    agw = {}
    for gn, (X, y, C) in groups.items():
        ws, ls, cs = g5.build_windows(X, y, C, "any")
        if ws: agw[gn] = (ws, ls, cs)
    tr, va, te, sm = g5.make_split("uci525_noco", agw, s)
    y_f = np.array([it[1] for it in te])
    assert len(y_f) == len(scores)
    yl_f = late_labels(y_f)
    tp = int((pred & (y_f == 1)).sum()); fp = int((pred & (y_f == 0)).sum())
    fn = int(((~pred) & (y_f == 1)).sum()); tn = int(((~pred) & (y_f == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (pred.sum() + (y_f == 1).sum())
    fpr = fp / (fp + tn) if fp + tn else 0.0
    ap = average_precision_score(y_f, scores); al = roc_auc_score(yl_f, scores); af = roc_auc_score(y_f, scores)
    p5 = (f1 + ap + al + prec + (1 - fpr)) / 5
    film_rows.append({"seed": s, "working_point_f1_check": abs(f1_chk - pr["f1"]) < 1e-3,
                      "original_paper5_late": pr["paper5_full_late"], "frozen_paper5_full_late": p5,
                      "frozen_auc_late": al, "frozen_auc_full": af, "frozen_pr_auc": ap,
                      "frozen_f1": f1, "frozen_precision": prec, "frozen_fpr": fpr,
                      "frozen_test_pos": int(y_f.sum()), "threshold_value": thr,
                      "note": "描述性重评分：FiLM训练健康窗按原全局P95定义，严格冻结协议需重训"})
json.dump(film_rows, open(f"{OUT}/film_frozen_rescored.json", "w"), indent=1, ensure_ascii=False)
for r in film_rows:
    print("film s%d: orig %.4f frozen %.4f (pos %d) wp_ok=%s" % (r["seed"], r["original_paper5_late"], r["frozen_paper5_full_late"], r["frozen_test_pos"], r["working_point_f1_check"]))
print("DONE")