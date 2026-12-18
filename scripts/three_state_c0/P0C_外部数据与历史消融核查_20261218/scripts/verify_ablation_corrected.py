# -*- coding: utf-8 -*-
"""P0-C 历史消融纠正标签独立复核：
1) 从raw_scores npz + 核定标签(windows.csv)独立重算各臂逐种子paper5_full及分量，比对复核rescored.csv；
2) 独立重算配对t/Holm（F1/F1aux/F2/F4），比对paired.csv与任务书给定值；F4保守三族敏感性；
3) 逐run config/per_seed审计（film_mode/vae_mode/mod_position/head_clip/KL权重/film参数量/收敛/失败记录）；
4) checkpoint film形状核验（单支路64 vs 双支路128）。
"""
import os, sys, io, json, glob
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(BASE)
ROOT = os.path.dirname(RES)
REF = os.path.join(ROOT, "04_实验结果汇总", "DS02_标签与基线复核_20261218")
ABL = os.path.join(RES, "主配置消融_20261217")
E3 = os.path.join(RES, "E3_工况处理四臂")
SEEDS = [42, 123, 456, 789, 2024]

win = pd.read_csv(os.path.join(REF, "windows.csv"))
te = win[win.split == "test"]
corr = {(int(u), int(t)): (int(y), int(l)) for u, t, y, l in te[["unit", "wt", "y", "late"]].to_numpy()}

def arm_files():
    m = {}
    for s in SEEDS:
        m[("full", s)] = os.path.join(E3, f"raw_scores_D_film_seed{s}.npz")
        if s != 456: m[("no", s)] = os.path.join(E3, f"raw_scores_A_none_seed{s}.npz")
        m[("scale", s)] = os.path.join(ABL, "G1_film_branch", "raw_scores", f"g1_scale_s{s}.npz")
        if s != 42: m[("shift", s)] = os.path.join(ABL, "G1_film_branch", "raw_scores", f"g1_shift_s{s}.npz")
        m[("det", s)] = os.path.join(ABL, "G2_strict_vae", "raw_scores", f"g2_det_s{s}.npz")
        m[("sampnokl", s)] = os.path.join(ABL, "G2_strict_vae", "raw_scores", f"g2_sampnokl_s{s}.npz")
        m[("concat", s)] = os.path.join(ABL, "G4_mod_position", "raw_scores", f"g4_concat_s{s}.npz")
        m[("resid", s)] = os.path.join(ABL, "G4_mod_position", "raw_scores", f"g4_resid_s{s}.npz")
        m[("perwin", s)] = os.path.join(ABL, "G3_norm_identity", "raw_scores", f"g3_perwin_s{s}.npz")
    return m

def metrics(s, y, yl, pred):
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    ap = average_precision_score(y, s); al = roc_auc_score(yl, s); af = roc_auc_score(y, s)
    score = (ap + al + f1 + prec + (1 - fpr)) / 5
    return dict(score=score, late=al, full=af, ap=ap, f1=f1, precision=prec, recall=rec, fpr=fpr, TP=tp, FP=fp)

rescored = pd.read_csv(os.path.join(REF, "rescored.csv"))
rs_all = rescored[rescored.unit == "all"].set_index(["arm", "seed"])
recomputed = {}; mismatch = []; old_label_check = {}
TEST_ORDER = [11, 14, 15, 20]
te_by_unit = {u: te[te.unit == u] for u in TEST_ORDER}
for (arm, s), path in sorted(arm_files().items()):
    if not os.path.exists(path):
        mismatch.append(f"MISSING {arm} s{s}: {path}"); continue
    z = np.load(path)
    if "units" in z.files:  # G1-G4格式：含val_scores/wt/units
        units, wt = z["units"], z["wt"]
        yc = np.array([corr[(int(u), int(t))][0] for u, t in zip(units, wt)], dtype=bool)
        lc = np.array([corr[(int(u), int(t))][1] for u, t in zip(units, wt)], dtype=bool)
        old_y, old_yl = z["y"], z["yl"]
        scores = z["scores"]
        thr = float(np.percentile(z["val_scores"], 99))
        pred = scores > thr
        old_label_check[f"{arm}_s{s}"] = {"npz_y_sum": int(old_y.sum()), "npz_yl_sum": int(old_yl.sum()),
                                          "corr_y_sum": int(yc.sum()), "corr_yl_sum": int(lc.sum()),
                                          "npz_labels_are_old": bool(np.array_equal(old_y, te.old.to_numpy()) and np.array_equal(old_yl, te.old_late.to_numpy()))}
        m = metrics(scores, yc, lc, pred)
    else:  # E3格式：逐机组scores/labels，工作点由json TP+FP重建（与复核audit.py同法）
        scores = np.concatenate([z[f"scores_{u}"] for u in TEST_ORDER])
        old_y = np.concatenate([z[f"labels_{u}"] for u in TEST_ORDER]).astype(bool)
        old_yl = te.old_late.to_numpy().astype(bool)
        yc = te.y.to_numpy().astype(bool); lc = te.late.to_numpy().astype(bool)
        jp = os.path.join(E3, f"e3_{'D_film' if arm == 'full' else 'A_none'}_seed{s}.json")
        ej = json.load(open(jp, encoding="utf-8-sig"))
        a99 = ej["all_scores"]["max_P99"]
        n = int(a99["TP"]) + int(a99["FP"])
        t_sorted = np.sort(scores)
        thr = float(t_sorted[-n])
        pred = scores >= thr
        if int((pred & old_y).sum()) != int(a99["TP"]) or int((pred & ~old_y).sum()) != int(a99["FP"]):
            mismatch.append(f"{arm} s{s} E3工作点重建TP/FP不符")
        old_label_check[f"{arm}_s{s}"] = {"npz_y_sum": int(old_y.sum()), "npz_yl_sum": int(old_yl.sum()),
                                          "corr_y_sum": int(yc.sum()), "corr_yl_sum": int(lc.sum()),
                                          "npz_labels_are_old": bool(np.array_equal(old_y.astype(int), te.old.to_numpy()))}
        m = metrics(scores, yc, lc, pred)
        m["working_point"] = "E3 TP+FP重建"
    recomputed[(arm, s)] = m
    if (arm, s) in rs_all.index:
        row = rs_all.loc[(arm, s)]
        for k in ["score", "late", "ap", "f1", "precision", "fpr"]:
            if abs(m[k] - float(row[k])) > 1e-6:
                mismatch.append(f"{arm} s{s} {k}: mine {m[k]:.6f} vs rescored {float(row[k]):.6f}")
    else:
        mismatch.append(f"{arm} s{s} not in rescored")

# ---- 配对重算 ----
def paired(a, b):
    ss = sorted(set(s for (arm, s) in recomputed if arm == a) & set(s for (arm, s) in recomputed if arm == b))
    d = np.array([recomputed[(a, s)]["score"] - recomputed[(b, s)]["score"] for s in ss])
    t, p = ttest_rel(d, np.zeros_like(d))
    return dict(A=a, B=b, n=len(ss), seeds=ss, diff=float(d.mean()), std=float(d.std(ddof=1)),
                positive=int((d > 0).sum()), p=float(p))

fams = {"F1": [("full", "scale"), ("full", "shift"), ("scale", "shift")],
        "F1aux": [("full", "no"), ("scale", "no"), ("shift", "no")],
        "F2": [("full", "det"), ("full", "sampnokl"), ("det", "sampnokl")],
        "F4": [("full", "concat"), ("full", "resid")]}
tests = []
for fam, pairs in fams.items():
    tmp = [paired(a, b) for a, b in pairs]
    adj = 0.0
    for j, z in enumerate(sorted(tmp, key=lambda x: x["p"])):
        adj = min(1.0, max(adj, (len(tmp) - j) * z["p"]))
        z["holm"] = adj
    for z in tmp: z["family"] = fam
    tests += tmp
# F4保守三族敏感性：repr五次发散按p=1计入第三比较
p_c = next(z["p"] for z in tests if z["family"] == "F4" and z["B"] == "concat")
p_r = next(z["p"] for z in tests if z["family"] == "F4" and z["B"] == "resid")
ps = sorted([p_c, p_r, 1.0]); adj = 0.0; sens = []
for j, p in enumerate(ps):
    adj = min(1.0, max(adj, (3 - j) * p)); sens.append(adj)
f4_sensitivity = {"p_concat_3fam": sens[0], "p_resid_3fam": sens[1], "p_repr_3fam": sens[2]}

paired_ref = pd.read_csv(os.path.join(REF, "paired.csv"))
pair_mismatch = []
for z in tests:
    row = paired_ref[(paired_ref.family == z["family"]) & (paired_ref.A == z["A"]) & (paired_ref.B == z["B"])]
    if len(row) != 1: pair_mismatch.append(f"missing ref {z['family']} {z['A']}-{z['B']}"); continue
    row = row.iloc[0]
    for k, rk in [("n", "n"), ("diff", "diff"), ("std", "std"), ("p", "p"), ("holm", "holm")]:
        if abs(float(z[k]) - float(row[rk])) > (1e-9 if k == "n" else 1e-6):
            pair_mismatch.append(f"{z['family']} {z['A']}-{z['B']} {k}: mine {z[k]} vs ref {row[rk]}")

# ---- config/per_seed/失败审计 ----
cfg_audit = []
groups = {"G1_film_branch": ["scale", "shift"], "G2_strict_vae": ["det", "sampnokl"],
          "G3_norm_identity": ["perwin"], "G4_mod_position": ["concat", "resid", "repr"]}
for gdir, arms in groups.items():
    for arm in arms:
        for s in SEEDS:
            tag = f"g{gdir[1]}_{arm}_s{s}"
            cp = os.path.join(ABL, gdir, "configs", tag + ".json")
            pp = os.path.join(ABL, gdir, "per_seed", tag + ".json")
            fp = os.path.join(ABL, gdir, "per_seed", tag + ".FAILED.json")
            rec = {"group": gdir, "arm": arm, "seed": s}
            if os.path.exists(cp):
                c = json.load(open(cp, encoding="utf-8"))
                a = c.get("args", {})
                rec.update({"film_mode": a.get("film_mode"), "vae_mode": a.get("vae_mode"),
                            "mod_position": a.get("mod_position"), "no_film": a.get("no_film"),
                            "head_clip": c.get("head_clip"), "KL_WEIGHT": c.get("KL_WEIGHT"),
                            "film_param_count_cfg": c.get("film_param_count"), "commit": c.get("commit", "")[:12]})
            if os.path.exists(pp):
                p = json.load(open(pp, encoding="utf-8"))
                rec.update({"converged": p.get("converged"), "film_param_count": p.get("film_param_count"),
                            "film_response": p.get("film_response_val"), "threshold_p99": p.get("threshold_p99_value")})
            if os.path.exists(fp):
                f = json.load(open(fp, encoding="utf-8"))
                rec.update({"FAILED": True, "status": f.get("status"), "diverged_epoch": f.get("diverged_epoch"),
                            "final_loss": f.get("final_loss")})
            cfg_audit.append(rec)

# ---- checkpoint film形状 ----
import torch
ckpt = {}
ck_targets = [("G1_film_branch", "g1_scale_s42"), ("G1_film_branch", "g1_shift_s123"),
              ("G2_strict_vae", "g2_det_s42"), ("G2_strict_vae", "g2_sampnokl_s42"),
              ("G3_norm_identity", "g3_perwin_s42"),
              ("G4_mod_position", "g4_concat_s42"), ("G4_mod_position", "g4_resid_s42")]
for gdir, tag in ck_targets:
    p = os.path.join(ABL, gdir, "checkpoints", tag + ".head.pt")
    if not os.path.exists(p):
        ckpt[tag] = "absent"; continue
    wrap = torch.load(p, map_location="cpu", weights_only=True)
    sd = wrap.get("head", wrap)
    fw = sd.get("film.weight")
    ckpt[tag] = {"film_weight_shape": list(fw.shape) if fw is not None else None,
                 "film_nonzero": bool(fw is not None and fw.abs().sum() > 0),
                 "film_mode_meta": wrap.get("film_mode"), "vae_mode_meta": wrap.get("vae_mode"),
                 "use_film_meta": wrap.get("use_film"),
                 "has_to_logvar": "to_logvar.weight" in sd,
                 "extra_module_keys": [k for k in sd if k.startswith(("res.", "film_rep."))][:4],
                 "n_keys": len(sd)}

rep = {"recomputed_vs_rescored_mismatch": mismatch,
       "paired_vs_ref_mismatch": pair_mismatch,
       "old_label_check": old_label_check,
       "paired_recomputed": tests, "f4_conservative_3fam": f4_sensitivity,
       "config_audit": cfg_audit, "checkpoint_film_shapes": ckpt,
       "n_runs_recomputed": len(recomputed)}
json.dump(rep, open(os.path.join(BASE, "ablation_corrected_verify.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print("recomputed runs:", len(recomputed))
print("rescored mismatches:", len(mismatch)); [print("  ", x) for x in mismatch[:10]]
print("paired mismatches:", len(pair_mismatch)); [print("  ", x) for x in pair_mismatch[:10]]
print("F4 conservative 3-fam:", f4_sensitivity)
print("checkpoints:", json.dumps(ckpt))
for z in tests:
    print(f"{z['family']} {z['A']}-{z['B']}: n={z['n']} diff={z['diff']:.4f} p={z['p']:.4f} holm={z['holm']:.4f}")
print("ALL PASS" if not mismatch and not pair_mismatch else "CHECK FAILURES")
