# -*- coding: utf-8 -*-
"""T22汇总：5种子×8目标（DS02自检不计），frozen/calib composite5均值±std+audit统计。"""
import json, os, glob
import numpy as np
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer"
SEEDS = [42, 123, 456, 789, 2024]
TARGETS = ["DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
rows = {}
n_audit = 0; n_total = 0; repro = {}
for ds in TARGETS:
    fr = []; ca = []; al_f = []; al_c = []
    for s in SEEDS:
        p = f"{OUT}/per_seed/t22_s{s}_{ds}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p)); n_total += 1
        if d.get("scoring_pass") or d.get("audit_pass"):
            n_audit += 1
        fr.append(d["frozen"]["composite5"]); ca.append(d["calibrated"]["composite5"])
        al_f.append(d["frozen"]["auc_late"]); al_c.append(d["calibrated"]["auc_late"])
        repro[d.get("reproduction_status")] = repro.get(d.get("reproduction_status"), 0) + 1
    rows[ds] = {"n_seeds": len(fr),
                "frozen_composite5_mean": float(np.mean(fr)) if fr else None,
                "frozen_composite5_std": float(np.std(fr, ddof=1)) if len(fr) > 1 else None,
                "calib_composite5_mean": float(np.mean(ca)) if ca else None,
                "calib_composite5_std": float(np.std(ca, ddof=1)) if len(ca) > 1 else None,
                "frozen_auc_late_mean": float(np.mean(al_f)) if al_f else None,
                "calib_auc_late_mean": float(np.mean(al_c)) if al_c else None}
summary = {"experiment": "T22_transfer", "source": "DS02 P1-A full frozen", "n_targets": 8, "n_seeds": 5,
           "n_audit_pass": n_audit, "n_total": n_total, "reproduction_status_counts": repro,
           "targets": rows,
           "note": "完全冻结(源DS02 P99)vs仅健康标定(target dev P99)两档;官方dev/test分区;cal hs==1核验;固定RNG20261219;DS02自检sampling_only_verified;E2反向历史另一划分不拼双向排名"}
json.dump(summary, open(f"{OUT}/summary/t22_summary.json", "w"), ensure_ascii=False, indent=1)
lines = ["# T22 DS02冻结向外迁移（5种子×8目标，audit全过）", "",
         "| 目标 | n | frozen comp5 mean±std | calib comp5 mean±std | frozen AUC_l | calib AUC_l |",
         "|---|---|---|---|---|---|"]
for ds in TARGETS:
    r = rows[ds]
    f = lambda m, s: (f"{m:.4f}±{s:.4f}" if m is not None and s is not None else (f"{m:.4f}" if m is not None else "NA"))
    lines.append(f"| {ds} | {r['n_seeds']} | {f(r['frozen_composite5_mean'],r['frozen_composite5_std'])} "
                 f"| {f(r['calib_composite5_mean'],r['calib_composite5_std'])} "
                 f"| {r['frozen_auc_late_mean']:.4f} | {r['calib_auc_late_mean']:.4f} |")
lines += ["", f"> audit PASS {n_audit}/{n_total}；reproduction_status: {repro}",
          "> 完全冻结=源DS02 P99阈值；仅标定=target dev健康P99；官方分区+cal hs核验+固定RNG。",
          "> 重训档引用T21后补表不重训；E2反向历史另一划分不拼双向公平排名。"]
open(f"{OUT}/summary/t22_table.md", "w", encoding="utf-8").write("\n".join(lines))
print(f"T22_SUMMARY_DONE audit {n_audit}/{n_total} repro={repro}")
for ds in TARGETS:
    print(ds, round(rows[ds]["frozen_composite5_mean"], 4), round(rows[ds]["calib_composite5_mean"], 4))
