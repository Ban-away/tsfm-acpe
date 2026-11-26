# -*- coding: utf-8 -*-
"""3W 过渡态旁证（CPU，跨领域工业过程，非燃机）。
正常包络带基线：class0 正常实例建逐通道 [P1,P99] 包络；连续评分=超包络通道比例。
按相位（normal=0 / transient=101-109 / steady=1-9）报告评分分布、AUC(vs正常)、正常P99校准阈值下TPR/FPR。
"""
from pathlib import Path
import json, os, glob, random
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = Path(os.getenv("3W_DATA", "/root/autodl-tmp/data/3W/dataset"))
OUT = Path(os.getenv("3W_OUT", "/root/autodl-tmp/logs_results/3W_transition"))
CHANNELS = ["P-PDG", "P-TPT", "T-TPT", "T-PDG"]
N_TRAIN_NORMAL = 60
N_TEST_NORMAL = 40
N_PER_FAULT = 12
SEED = 42
MINROWS = 100


def phase_of(c):
    if pd.isna(c): return "normal"
    c = int(c)
    if c == 0: return "normal"
    if 101 <= c <= 109: return "transient"
    if 1 <= c <= 9: return "steady"
    return "other"


def load_sample(cls, n, rng):
    fs = sorted(glob.glob(str(DATA / cls / "*.parquet")))
    rng.shuffle(fs)
    out = []
    for f in fs:
        if len(out) >= n: break
        d = pd.read_parquet(f, columns=CHANNELS + ["class"])
        d = d.dropna(subset=CHANNELS)
        if len(d) > MINROWS:
            out.append((Path(f).name, d))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    train_normal = load_sample("0", N_TRAIN_NORMAL, rng)
    lo = {}; hi = {}
    for ch in CHANNELS:
        vals = np.concatenate([d[ch].to_numpy(float) for _, d in train_normal])
        lo[ch] = float(np.quantile(vals, 0.01)); hi[ch] = float(np.quantile(vals, 0.99))
    (OUT / "envelope.json").write_text(json.dumps({c: [lo[c], hi[c]] for c in CHANNELS}, indent=2), encoding="utf-8")
    L = np.array([lo[c] for c in CHANNELS]); H = np.array([hi[c] for c in CHANNELS])

    def score(d):
        X = d[CHANNELS].to_numpy(float)
        return ((X < L) | (X > H)).mean(axis=1)

    # 正常测试评分 -> 校准阈值 + FPR
    test_normal = load_sample("0", N_TEST_NORMAL, rng)
    normal_scores = np.concatenate([score(d) for _, d in test_normal])
    theta = float(np.quantile(normal_scores, 0.99))
    fpr_normal = float(np.mean(normal_scores > theta))

    # 故障按相位收集评分
    phase_scores = {"transient": [], "steady": []}
    records = []
    for cls in range(1, 10):
        for name, d in load_sample(str(cls), N_PER_FAULT, rng):
            s = score(d); ph = d["class"].map(phase_of).to_numpy()
            for phase in ["transient", "steady"]:
                mask = ph == phase
                if mask.sum() > 50:
                    sp = s[mask]; phase_scores[phase].append(sp)
                    records.append({"file": name, "fault_class": cls, "phase": phase,
                                    "mean_score": float(sp.mean()), "tpr_theta": float(np.mean(sp > theta)),
                                    "n_points": int(mask.sum())})
    summary = {"n_train_normal": len(train_normal), "n_test_normal": len(test_normal),
               "theta_p99": theta, "fpr_normal": fpr_normal,
               "normal_mean_score": float(normal_scores.mean())}
    for phase in ["transient", "steady"]:
        if phase_scores[phase]:
            allp = np.concatenate(phase_scores[phase])
            # AUC: 故障相位 vs 正常（下采样正常到同量级以平衡）
            ns = normal_scores
            if len(ns) > len(allp):
                ns = np.random.default_rng(SEED).choice(ns, len(allp), replace=False)
            y = np.concatenate([np.ones(len(allp)), np.zeros(len(ns))])
            sc = np.concatenate([allp, ns])
            auc = roc_auc_score(y, sc) if len(np.unique(y)) == 2 else None
            summary[f"{phase}_auc_vs_normal"] = float(auc) if auc else None
            summary[f"{phase}_tpr"] = float(np.mean(allp > theta))
            summary[f"{phase}_mean_score"] = float(allp.mean())
            summary[f"{phase}_n_instances"] = len(phase_scores[phase])
    pd.DataFrame(records).to_csv(OUT / "metrics_by_instance.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
