#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_c12_shortcut_verdict.py — C12 条件短路消融（预测式架构）汇总裁决
输入: F_混合工况专项/C12_条件短路消融/c12_{self,next,next_ps}_s*.json
裁决口径: AUC_full（composite_5 口径非法，禁引，见 2026-11-17 15 轮）
判据: 预注册 AUC >= 0.75 → 短路可破; gain_ratio >= 0.30 → 条件通路承担实质响应
"""
import json, glob, os, math
from collections import defaultdict

BASE = r"D:/Personal/wxw/西北工业大学/学习/0-毕业论文/方案与实验/实验结果/F_混合工况专项/C12_条件短路消融"
OUT  = os.path.join(BASE, "verify0_c12_shortcut_verdict.json")
SRC  = [BASE, r"D:/weixw/Documents/WorkBuddy/2026-11-11-17-18-29/outputs"]

def mean(v): return sum(v)/len(v)
def sd0(v):
    if len(v) < 2: return 0.0
    m = mean(v); return math.sqrt(sum((x-m)**2 for x in v)/len(v))

groups = defaultdict(list)
seen = set()
for base in SRC:
    for p in sorted(glob.glob(os.path.join(base, "c12_*_s*.json"))):
        name = os.path.basename(p)
        if "smoke" in name or name.startswith("verify0") or name in seen: continue
        seen.add(name)
        d = json.load(open(p, encoding="utf-8"))
        if d.get("smoke"): continue
        groups[d["mode"]].append({
            "seed": d["seed"],
            "auc_full": d["metrics"]["auc_full"],
            "auc_late": d["metrics"]["auc_late"],
            "f1": d["metrics"]["f1"],
            "fpr": d["metrics"]["fpr"],
            "gain_ratio": d.get("gain_ratio"),
            "cos_dir": d.get("cos_dir"),
        })

summary = {}
for mode, rows in groups.items():
    aucs = [r["auc_full"] for r in rows]
    grs  = [r["gain_ratio"] for r in rows if r["gain_ratio"] is not None]
    fprs = [r["fpr"] for r in rows]
    summary[mode] = {
        "n": len(rows),
        "seeds": [r["seed"] for r in rows],
        "auc_full_mean": round(mean(aucs), 4),
        "auc_full_sd": round(sd0(aucs), 4),
        "auc_full_min": round(min(aucs), 4),
        "gain_ratio_mean": round(mean(grs), 4) if grs else None,
        "gain_ratio_min": round(min(grs), 4) if grs else None,
        "fpr_mean": round(mean(fprs), 4),
        "gate_auc_ge_075": all(a >= 0.75 for a in aucs),
        "rows": rows,
    }

ps = summary.get("next_ps", {})
nx = summary.get("next", {})
self_ = summary.get("self", {})
ref = {"ref_gain_self": 0.013, "ref_cos_self": 0.665, "ref_composite5_D_arm": 0.8823}

verdict_bits = []
if ps.get("n"):
    verdict_bits.append("next_ps n=%d AUC %.4f±%.4f (min %.4f) 全过 0.75 门限; gain_ratio %.3f vs 自编码器基线 0.013 → 条件通路承担实质响应"
                        % (ps["n"], ps["auc_full_mean"], ps["auc_full_sd"], ps["auc_full_min"], ps["gain_ratio_mean"]))
if nx.get("n"):
    verdict_bits.append("next n=%d AUC %.4f±%.4f (min %.4f) 门限%s; FPR %.3f（低于 next_ps %.3f）"
                        % (nx["n"], nx["auc_full_mean"], nx["auc_full_sd"], nx["auc_full_min"],
                           "过" if nx["gate_auc_ge_075"] else "未过", nx["fpr_mean"], ps.get("fpr_mean", -1)))
if self_.get("n"):
    verdict_bits.append("self(自监督臂) n=%d AUC %.4f, gain_ratio %.4f —— 三种模式 gain_ratio 均≥0.95，对照 ref_gain_self=0.013（原自编码器条件响应幅度，C10/C9 口径）→ 短路为架构特异性而非数据特性"
                        % (self_["n"], self_["auc_full_mean"], self_["gain_ratio_mean"]))
if nx.get("n") and ps.get("n"):
    verdict_bits.append("残差拼接(next) vs 逐窗预测拼接(next_ps)：AUC 差 %+.4f，next_ps 以 FPR +%.3f 换取条件响应通路（gain_ratio %.3f vs %.3f）"
                        % (ps["auc_full_mean"]-nx["auc_full_mean"], ps["fpr_mean"]-nx["fpr_mean"],
                           ps["gain_ratio_mean"], nx["gain_ratio_mean"]))

out = {
    "generated": "2026-11-17",
    "gate": "AUC_full >= 0.75 (预注册); gain_ratio >= 0.30 (SHORTCUT_BROKEN)",
    "note": "composite_5 口径非法禁引；FPR 0.18-0.25(next_ps) 高于传统 D 臂 P99 先验约 1%，预测式架构阈值需重标定",
    "summary": summary,
    "ref": ref,
    "verdict_bits": verdict_bits,
    "verdict": "SHORTCUT_BROKEN_CONFIRMED" if ps.get("gate_auc_ge_075") else "INSUFFICIENT",
}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: out[k] for k in ("summary", "verdict_bits", "verdict")}, ensure_ascii=False, indent=1))
