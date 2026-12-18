# -*- coding: utf-8 -*-
"""P0-C DS04/DS07 hs结构+旧缓存核查+全部对照同更正（服务器，CPU只读原文件）。
- 核查h5：循环起始/连续、hs单调/回跳/循环内翻转、起点是否在循环边界；
- v2起点=首个hs==0原始行；与两处旧缓存labels_DS04/DS07.csv的t_s_row比对（旧算法复现）；
- 逐窗重标签：训练/验证健康窗(cyc<3)与测试窗(wt>=60)，统计误标窗；
- p0_unified A/D全部有效run：由max_P99 TP/FP重建工作点（阈值与标签无关），
  用核定标签重算paper5_full等指标，D-A逐种子配对（DS07 D按实际有效n=4）。
输出 /root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_ds04_ds07_correction/
"""
import os, sys, io, json, glob, hashlib
import numpy as np, pandas as pd, h5py
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import ttest_rel
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_ds04_ds07_correction"
os.makedirs(OUT, exist_ok=True)
RES = "/root/autodl-tmp/code/runs/full_validation"
CACHES = ["/root/autodl-tmp/code/runs/cache", "/root/autodl-tmp/pilot/repo/runs/cache"]
W = 60; STR = 60
TRAIN = [1, 2, 3, 4, 5, 6]; TEST = [7, 8, 9, 10]
SEEDS = [42, 123, 456, 789, 2024]
rep = {}

def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()

for ds in ["DS04", "DS07"]:
    path = f"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_{ds}.h5"
    info = {"h5": path, "h5_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "units": {}}
    units_data = {}
    with h5py.File(path, "r") as f:
        parts = {}
        for sp in ("dev", "test"):
            if f"A_{sp}" in f:
                parts[sp] = f[f"A_{sp}"][:]
        for sp, A in parts.items():
            for u in pd.unique(A[:, 0]).astype(int):
                m = A[:, 0] == u
                idx = np.flatnonzero(m)
                Au = A[m]
                cyc, hs = Au[:, 1].astype(int), Au[:, 3]
                n = len(cyc)
                contiguous = bool(idx[-1] - idx[0] + 1 == len(idx))
                zi = np.flatnonzero(hs == 0)
                start = int(zi[0]) if len(zi) else -1
                hs_c = pd.Series(hs).groupby(cyc).mean()
                pos = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else -1
                old_local = int(np.argmax(cyc == pos)) if pos >= 0 else -1
                units_data[int(u)] = dict(sp=sp, first_row=int(idx[0]), cyc=cyc, hs=hs, n=n,
                                          start=start, old_local=old_local,
                                          onset_cycle=int(cyc[start]) if start >= 0 else -1)
                info["units"][str(u)] = {
                    "split": sp, "n_rows": n, "contiguous": contiguous,
                    "cycle_start": int(cyc[0]), "cycle_end": int(cyc[-1]),
                    "cycles_contiguous": bool(np.array_equal(np.unique(cyc), np.arange(cyc[0], cyc[-1] + 1))),
                    "hs_values": sorted(set(hs.tolist())), "hs_monotone_nonincreasing": bool(np.all(np.diff(hs) <= 0)),
                    "state_rollback": bool(np.any(np.diff(hs) > 0)),
                    "within_cycle_flip": bool((pd.Series(hs).groupby(cyc).nunique() > 1).any()),
                    "all_healthy": start < 0, "degraded_at_start": start == 0,
                    "onset_local_row_v2": start, "onset_cycle_v2": int(cyc[start]) if start >= 0 else -1,
                    "onset_at_cycle_boundary": bool(start > 0 and cyc[start] != cyc[start - 1]),
                    "old_local_row_bug": old_local, "row_shift": start - old_local if start >= 0 else None}
    # 旧缓存比对
    info["old_caches"] = {}
    for cd in CACHES:
        p = os.path.join(cd, f"labels_{ds}.csv")
        if not os.path.exists(p):
            info["old_caches"][cd] = "absent"; continue
        df = pd.read_csv(p)
        rows = {}
        for r in df.itertuples():
            u = int(r.unit)
            ud = units_data.get(u)
            rows[str(u)] = {"cache_t_s_row": int(r.t_s_row),
                            "cache_t_s_local": int(r.t_s_row) - ud["first_row"] if ud else None,
                            "v2_t_s_local": ud["start"] if ud else None,
                            "old_bug_reproduced": (int(r.t_s_row) - ud["first_row"] == ud["old_local"]) if ud else None,
                            "needs_correction": (int(r.t_s_row) - ud["first_row"] != ud["start"]) if ud else None}
        info["old_caches"][cd] = {"md5": md5(p), "rows": rows}
    # 逐窗重标签
    win_stats = {"train_windows": 0, "val_windows": 0, "test_windows": 0,
                 "test_relabel": 0, "train_val_relabel": 0, "per_test_unit": {}}
    test_labels = {}
    for u in TRAIN + TEST:
        ud = units_data[u]
        cyc, hs, n = ud["cyc"], ud["hs"], ud["n"]
        wt = np.arange(W - 1, n - 2, STR)
        if u in TRAIN:
            wt = wt[cyc[wt + 1] < 3]
            nv = int(0.2 * len(wt))
            win_stats["train_windows"] += len(wt) - nv; win_stats["val_windows"] += nv
            # 健康窗应全在起点前
            if ud["start"] >= 0:
                bad = int(((wt + 1) >= ud["old_local"]).sum() - ((wt + 1) >= ud["start"]).sum())
                win_stats["train_val_relabel"] += bad
        else:
            wt = wt[wt >= W]
            y_old = (wt + 1) >= ud["old_local"]
            y_new = (wt + 1) >= ud["start"]
            yl_old = (wt + 1) >= (ud["old_local"] + 0.5 * (n - ud["old_local"]))
            yl_new = (wt + 1) >= (ud["start"] + 0.5 * (n - ud["start"]))
            rl = int((y_old & ~y_new).sum())
            win_stats["test_windows"] += len(wt); win_stats["test_relabel"] += rl
            win_stats["per_test_unit"][str(u)] = {"n": len(wt), "y_old": int(y_old.sum()), "y_new": int(y_new.sum()),
                                                  "yl_old": int(yl_old.sum()), "yl_new": int(yl_new.sum()), "relabel": rl}
            test_labels[u] = (y_old, y_new, yl_old, yl_new, wt)
    info["window_stats"] = win_stats
    # p0_unified A/D 重评分
    arms = {}
    for arm, tagarm in [("A", "A"), ("D", "D")]:
        per_seed = {}
        for s in SEEDS:
            jp = f"{RES}/p0_unified_ncm_{ds}_{tagarm}_s{s}.json"
            np_ = jp.replace(".json", ".npz")
            if not os.path.exists(jp):
                per_seed[str(s)] = {"status": "missing"}; continue
            if not os.path.exists(np_):
                per_seed[str(s)] = {"status": "no_npz"}; continue
            d = json.load(open(jp))["finetune_c0"]
            m99 = d["all_score_results"]["max_P99"]
            z = np.load(np_)
            scores = z["scores"]
            y_old_cat = np.concatenate([test_labels[u][0] for u in TEST])
            y_new_cat = np.concatenate([test_labels[u][1] for u in TEST])
            yl_new_cat = np.concatenate([test_labels[u][3] for u in TEST])
            if not np.array_equal(z["y"].astype(bool), y_old_cat):
                per_seed[str(s)] = {"status": "npz_y_mismatch"}; continue
            n = int(m99["TP"]) + int(m99["FP"])
            thr = float(np.sort(scores)[-n])
            pred = scores >= thr
            if int((pred & y_old_cat).sum()) != int(m99["TP"]) or int((pred & ~y_old_cat).sum()) != int(m99["FP"]):
                per_seed[str(s)] = {"status": "workpoint_mismatch"}; continue
            tp = int((pred & y_new_cat).sum()); fp = int((pred & ~y_new_cat).sum())
            fn = int((~pred & y_new_cat).sum()); tn = int((~pred & ~y_new_cat).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            f1 = 2 * tp / (pred.sum() + y_new_cat.sum())
            fpr = fp / (fp + tn) if fp + tn else 0.0
            ap = average_precision_score(y_new_cat, scores)
            al = roc_auc_score(yl_new_cat, scores); af = roc_auc_score(y_new_cat, scores)
            p5 = (f1 + ap + al + prec + (1 - fpr)) / 5
            per_seed[str(s)] = {"status": "ok", "paper5_full_old": m99.get("paper5_full"),
                                "paper5_full_corrected": p5, "auc_late_corrected": al, "auc_full_corrected": af,
                                "pr_auc_full_corrected": ap, "f1_corrected": f1, "prec_corrected": prec,
                                "fpr_corrected": fpr, "TP_corrected": tp, "FP_corrected": fp,
                                "threshold_value": thr, "head_clip": d["config"].get("head_clip")}
        ok = {k: v for k, v in per_seed.items() if v.get("status") == "ok"}
        vals = [v["paper5_full_corrected"] for v in ok.values()]
        arms[arm] = {"per_seed": per_seed, "n_ok": len(ok),
                     "mean_corrected": float(np.mean(vals)) if vals else None,
                     "std_corrected_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
    # D-A 配对
    common = sorted(set(arms["A"]["per_seed"]) & set(arms["D"]["per_seed"]))
    common = [s for s in common if arms["A"]["per_seed"][s].get("status") == "ok" and arms["D"]["per_seed"][s].get("status") == "ok"]
    diffs = np.array([arms["D"]["per_seed"][s]["paper5_full_corrected"] - arms["A"]["per_seed"][s]["paper5_full_corrected"] for s in common])
    paired = {"seeds": [int(s) for s in common], "n": len(common),
              "diff_mean": float(diffs.mean()) if len(diffs) else None,
              "diff_std_ddof1": float(diffs.std(ddof=1)) if len(diffs) > 1 else None,
              "per_seed_diff": {s: float(d) for s, d in zip(common, diffs)}}
    if len(diffs) > 1:
        t, p = ttest_rel(diffs, np.zeros_like(diffs))
        paired["t"] = float(t); paired["p_raw"] = float(p)
    info["arms_corrected"] = arms; info["D_minus_A_paired"] = paired
    rep[ds] = info
    print(f"== {ds}: test_relabel={win_stats['test_relabel']} train_val_relabel={win_stats['train_val_relabel']} "
          f"test_windows={win_stats['test_windows']}")
    for u in TEST:
        print("  u%d:" % u, win_stats["per_test_unit"][str(u)])
    print("  D-A paired:", json.dumps(paired, ensure_ascii=False))

json.dump(rep, open(f"{OUT}/ds04_ds07_correction.json", "w"), indent=1, ensure_ascii=False)
print("Saved", OUT)