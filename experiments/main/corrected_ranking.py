# -*- coding: utf-8 -*-
"""后处理脚本：从已有JSON的all_scores重新计算5指标综合得分。
不修改chronos_universal_val.py，独立运行。

修正1：综合得分8指标→5指标(去掉R/FNR完全重复)
修正2：选择范围24组合→6组合(固定max分数，只扫描6个阈值)
"""
import json, os, sys, io, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"

json_files = [
    "chronos_universal_gpu0.json", "chronos_universal_gpu1.json", 
    "chronos_universal_gpu2.json",
    "chronos_universal_gpu0_gc.json", "chronos_universal_gpu0_lr15.json",
    "chronos_universal_gpu0_missing.json", "chronos_universal_gpu1_missing.json",
    "chronos_universal_gpu0_full.json", "chronos_universal_gpu1_full.json",
    "chronos_universal_gpu2_full.json",
    "chronos_b0j_gpu0.json", "chronos_b0j_gpu2.json",
]

# 修正后的综合得分公式：5指标(去掉R/FNR)
def composite_5(m):
    return (m["auc_late"] + m["auc_full"] + m["f1"] + m["acc"] + (1 - m["fpr"])) / 5

# 旧公式：8指标
def composite_8(m):
    return (m["auc_late"] + m["auc_full"] + m["f1"] + m["prec"] + m["rec"] + m["acc"] + (1 - m["fpr"]) + (1 - m["fnr"])) / 8

# 收集所有配置
results = []
for jf in json_files:
    try:
        with open(os.path.join(RES, jf)) as f:
            data = json.load(f)
        for name, result in data.items():
            if "all_scores" in result:
                # 旧公式：24组合中选最优
                best_old_val = -1; best_old_combo = ""; best_old_m = {}
                # 新公式：6组合(max×6阈值)中选最优
                best_new_val = -1; best_new_combo = ""; best_new_m = {}
                for combo, m in result["all_scores"].items():
                    if "f1" not in m: continue
                    # 旧公式(24组合)
                    val_old = composite_8(m)
                    if val_old > best_old_val:
                        best_old_val = val_old; best_old_combo = combo; best_old_m = m
                    # 新公式(只看max分数×6阈值=6组合)
                    if combo.startswith("max_"):
                        val_new = composite_5(m)
                        if val_new > best_new_val:
                            best_new_val = val_new; best_new_combo = combo; best_new_m = m
                
                if best_new_m:
                    results.append({
                        "name": name,
                        "old_composite": best_old_val,
                        "old_combo": best_old_combo,
                        "old_f1": best_old_m.get("f1", 0),
                        "old_fpr": best_old_m.get("fpr", 0),
                        "new_composite": best_new_val,
                        "new_combo": best_new_combo,
                        "new_f1": best_new_m.get("f1", 0),
                        "new_fpr": best_new_m.get("fpr", 0),
                        "new_fnr": best_new_m.get("fnr", 0),
                        "new_prec": best_new_m.get("prec", 0),
                        "new_rec": best_new_m.get("rec", 0),
                        "new_acc": best_new_m.get("acc", 0),
                        "new_auc_late": best_new_m.get("auc_late", 0),
                        "new_auc_full": best_new_m.get("auc_full", 0),
                        "file": jf,
                    })
    except:
        pass

print(f"共{len(results)}个配置\n")

# 对比旧公式 vs 新公式
print("=" * 120)
print("旧公式(8指标×24组合) vs 新公式(5指标×6组合) Top10对比")
print("=" * 120)

old_ranked = sorted(results, key=lambda x: -x["old_composite"])
new_ranked = sorted(results, key=lambda x: -x["new_composite"])

print(f"\n{'排名':>4s} | {'旧公式Top10':50s} | {'新公式Top10':50s}")
print("-" * 120)
for i in range(10):
    old = old_ranked[i] if i < len(old_ranked) else None
    new = new_ranked[i] if i < len(new_ranked) else None
    old_str = f"{old['name'][:35]:35s} {old['old_composite']:.4f} F1={old['old_f1']:.4f} FPR={old['old_fpr']:.4f}({old['old_combo']})" if old else ""
    new_str = f"{new['name'][:35]:35s} {new['new_composite']:.4f} F1={new['new_f1']:.4f} FPR={new['new_fpr']:.4f}({new['new_combo']})" if new else ""
    print(f"{i+1:4d} | {old_str:50s} | {new_str:50s}")

# Top5一致性
old_top5 = set(r["name"] for r in old_ranked[:5])
new_top5 = set(r["name"] for r in new_ranked[:5])
overlap = len(old_top5 & new_top5)
print(f"\nTop5一致性: {overlap}/5")
print(f"旧Top5: {[r['name'] for r in old_ranked[:5]]}")
print(f"新Top5: {[r['name'] for r in new_ranked[:5]]}")

# 新公式完整排名
print(f"\n{'='*120}")
print("新公式(5指标×6组合) 完整排名")
print("=" * 120)
for i, r in enumerate(new_ranked):
    print(f"{i+1:3d}. {r['name']:40s} 综合={r['new_composite']:.4f} "
          f"F1={r['new_f1']:.4f} FPR={r['new_fpr']:.4f} FNR={r['new_fnr']:.4f} "
          f"P={r['new_prec']:.4f} R={r['new_rec']:.4f} acc={r['new_acc']:.4f} "
          f"AUC_l={r['new_auc_late']:.4f} AUC_f={r['new_auc_full']:.4f} ({r['new_combo']})")

# 保存修正后的结果
output_file = os.path.join(RES, "corrected_ranking.json")
with open(output_file, "w") as f:
    json.dump([{
        "rank": i+1,
        "name": r["name"],
        "composite_5": r["new_composite"],
        "combo": r["new_combo"],
        "metrics": {
            "f1": r["new_f1"], "fpr": r["new_fpr"], "fnr": r["new_fnr"],
            "prec": r["new_prec"], "rec": r["new_rec"], "acc": r["new_acc"],
            "auc_late": r["new_auc_late"], "auc_full": r["new_auc_full"],
        },
        "old_composite_8": r["old_composite"],
        "old_combo": r["old_combo"],
        "file": r["file"],
    } for i, r in enumerate(new_ranked)], f, indent=2)
print(f"\n修正后排名已保存: {output_file}")
