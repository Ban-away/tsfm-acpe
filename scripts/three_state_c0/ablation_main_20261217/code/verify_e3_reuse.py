# -*- coding: utf-8 -*-
"""t2: E3 复用臂(full=D_film, noFiLM=A_none) 入族前核对。
本地运行：config 与主协议一致 + npz 复算 paper5_full 与 e3_fixed_rule_scores 一致。"""
import json, os, sys
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "E3_工况处理四臂")
BASE = os.path.abspath(BASE)
try:
    from sklearn.metrics import average_precision_score
    def ap(y, s): return float(average_precision_score(y, s))
except ImportError:
    def ap(y, s):
        order = np.argsort(-s); ys = y[order]; ss = s[order]
        tp = np.cumsum(ys); prec = tp / np.arange(1, len(ys) + 1)
        return float((prec * ys).sum() / ys.sum())

MAIN_CFG = {"W": 60, "STR": 60, "EP": 300, "BS": 64, "LATENT": 64, "BETA": 0.001,
            "WD": 0.001, "LR_ENC": 0.001, "LR_HEAD": 0.005, "GRAD_CLIP": 1.0,
            "LOSS_TYPE": "mae", "DROP": 0.2}
SEEDS = [42, 123, 456, 789, 2024]
fixed = json.load(open(os.path.join(BASE, "e3_fixed_rule_scores.json"), encoding="utf-8"))

out = {}
for arm, key in [("D_film", "D_film"), ("A_none", "A_none")]:
    rows = []
    for i, s in enumerate(SEEDS):
        j = json.load(open(os.path.join(BASE, f"e3_{arm}_seed{s}.json"), encoding="utf-8"))
        cfg = j["config"]
        cfg_ok = all(cfg.get(k) == v for k, v in MAIN_CFG.items())
        m = j["all_scores"]["max_P99"]
        z = np.load(os.path.join(BASE, f"raw_scores_{arm}_seed{s}.npz"))
        keys = list(z.files)
        # E3 npz 按机组存放；按 TEST=[11,14,15,20] 顺序拼接（与 p0_ncm 一致）
        scores = np.concatenate([z[f"scores_{u}"] for u in [11, 14, 15, 20]])
        y = np.concatenate([z[f"labels_{u}"] for u in [11, 14, 15, 20]])
        pr_full = ap(y, scores)
        p5f = (m["f1"] + pr_full + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5
        ref = fixed[key]["fixed_per_seed"][i]
        rows.append({"seed": s, "config_ok": cfg_ok, "npz_keys": keys,
                     "n_pos": int(y.sum()), "n_neg": int((~y.astype(bool)).sum()),
                     "pr_auc_full_recomputed": pr_full,
                     "paper5_full_recomputed": p5f, "fixed_ref": ref,
                     "abs_diff": abs(p5f - ref),
                     "auc_late": m["auc_late"], "auc_full": m["auc_full"], "f1": m["f1"],
                     "prec": m["prec"], "rec": m["rec"], "fpr": m["fpr"],
                     "use_film": cfg.get("use_film"), "use_vae": cfg.get("use_vae")})
    out[arm] = rows
    print(f"=== {arm} ===")
    for r in rows:
        print(f"seed={r['seed']} cfg_ok={r['config_ok']} p5f={r['paper5_full_recomputed']:.6f} "
              f"ref={r['fixed_ref']} diff={r['abs_diff']:.6f} pr_full={r['pr_auc_full_recomputed']:.4f} "
              f"auc_late={r['auc_late']:.4f} n={r['n_pos']}/{r['n_neg']} keys={r['npz_keys']}")

# 已知偏差：A_none seed456 归档为 BS8（captain 批准按 BS64 补跑替换，见 t2 决策）。
known_dev = [("A_none", 456)]
for arm, s in known_dev:
    for r in out[arm]:
        if r["seed"] == s:
            r["known_deviation"] = "BS8归档，BS64补跑(g1_no_s456)替换入F1aux；BS8仅敏感性"
ok = all((r["config_ok"] or (arm, r["seed"]) in known_dev) and r["abs_diff"] < 5e-4
         for arm, rows in out.items() for r in rows)
out["all_ok"] = ok
out["known_deviations"] = [{"arm": a, "seed": s, "note": "BS8→BS64补跑替换"} for a, s in known_dev]
print("ALL_OK" if ok else "MISMATCH_FOUND")
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "G1_film_branch", "summary", "e3_reuse_verification.json")
os.makedirs(os.path.dirname(dst), exist_ok=True)
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved:", os.path.abspath(dst))
sys.exit(0 if ok else 1)
