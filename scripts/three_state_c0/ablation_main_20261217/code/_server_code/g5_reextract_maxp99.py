# -*- coding: utf-8 -*-
"""t8 G5部分4：DS04/DS07/fdDS04 p0_unified A/D 主表重提取固定 max_P99（无需重训）。
head_clip=True 表注混杂；fdDS04 val_ratio=0.2 与 clean_fdi 0.15 不混排。
DS07 D_s456 用重跑 per_seed（若收敛）替换原发散记录。"""
import json, os, glob
import numpy as np

RES = "/root/autodl-tmp/code/runs/full_validation"
G5 = "/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset"
SEEDS = [42, 123, 456, 789, 2024]
out = {"protocol_note": "固定max_P99重提取（原json best为事后选择）；head_clip=True混杂表注；fdDS04 val0.2不与clean_fdi val0.15混排",
       "datasets": {}}

def extract(pattern, ds, arm):
    rows = {}
    for s in SEEDS:
        f = f"{RES}/{pattern.format(s=s)}"
        if not os.path.exists(f):
            rows[str(s)] = {"status": "missing"}; continue
        d = json.load(open(f))
        r = d.get("finetune_c0", {})
        m = r.get("all_score_results", {}).get("max_P99")
        if m is None:
            rows[str(s)] = {"status": "no_max_P99"}; continue
        rows[str(s)] = {"status": "ok", "paper5_full": m.get("paper5_full"), "paper5": m.get("paper5"),
                        "auc_late": m.get("auc_late"), "auc_full": m.get("auc_full"),
                        "f1": m.get("f1"), "prec": m.get("prec"), "fpr": m.get("fpr"),
                        "head_clip": r.get("config", {}).get("head_clip"),
                        "file": os.path.basename(f)}
    ok = [r["paper5_full"] for r in rows.values() if r.get("status") == "ok" and r.get("paper5_full") is not None]
    return {"per_seed": rows, "n_ok": len(ok),
            "paper5_full_mean": float(np.mean(ok)) if ok else None,
            "paper5_full_std_ddof1": float(np.std(ok, ddof=1)) if len(ok) > 1 else None}

for ds, pat_a, pat_d in [
    ("DS04", "p0_unified_ncm_DS04_A_s{s}.json", "p0_unified_ncm_DS04_D_s{s}.json"),
    ("DS07", "p0_unified_ncm_DS07_A_s{s}.json", "p0_unified_ncm_DS07_D_s{s}.json"),
    ("fdDS04", "p0_unified_fdDS04_A_s{s}.json", "p0_unified_fdDS04_D_s{s}.json")]:
    out["datasets"][ds] = {"A_nofilm": extract(pat_a, ds, "A"), "D_film": extract(pat_d, ds, "D")}

# DS07 D_s456 重跑替换
rp = f"{G5}/per_seed/ncm_DS07_D_s456.json"
if os.path.exists(rp):
    j = json.load(open(rp))
    m = j["primary_metrics"]
    out["datasets"]["DS07"]["D_film"]["per_seed"]["456"] = {
        "status": "ok_rerun", "paper5_full": m["paper5_full"], "auc_late": m["auc_late"],
        "auc_full": m["auc_full"], "f1": m["f1"], "prec": m["prec"], "fpr": m["fpr"],
        "head_clip": True, "file": "G5_cross_dataset/per_seed/ncm_DS07_D_s456.json",
        "note": "原ep167发散，按DS07 D系列协议(head_clip=True)重跑"}
    ok = [r["paper5_full"] for r in out["datasets"]["DS07"]["D_film"]["per_seed"].values()
          if r.get("status", "").startswith("ok") and r.get("paper5_full") is not None]
    out["datasets"]["DS07"]["D_film"]["n_ok"] = len(ok)
    out["datasets"]["DS07"]["D_film"]["paper5_full_mean"] = float(np.mean(ok)) if ok else None
    out["datasets"]["DS07"]["D_film"]["paper5_full_std_ddof1"] = float(np.std(ok, ddof=1)) if len(ok) > 1 else None
elif os.path.exists(f"{G5}/per_seed/ncm_DS07_D_s456.FAILED.json"):
    out["datasets"]["DS07"]["D_film"]["per_seed"]["456"] = {"status": "diverged_rerun", "note": "重跑再发散→按4种子+排除说明报告"}

os.makedirs(f"{G5}/summary", exist_ok=True)
json.dump(out, open(f"{G5}/summary/g5_maxp99_reextract.json", "w"), ensure_ascii=False, indent=1)
for ds, d in out["datasets"].items():
    for arm in ["A_nofilm", "D_film"]:
        a = d[arm]
        print(ds, arm, "n_ok=", a["n_ok"], "mean=", a["paper5_full_mean"])
print("REEXTRACT_DONE")
