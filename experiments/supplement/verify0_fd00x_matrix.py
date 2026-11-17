# -*- coding: utf-8 -*-
"""fd00x_matrix.py — FD00x 全臂矩阵（A/B/D × 4 数据集），2026-11-17
统一口径提示：score 用 AUC_full 而非 AUC_late，不可与 DS02 paper-5 比高度。
"""
import glob
import json
import os
import re
import numpy as np

D = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项"

recs = {}
for p in glob.glob(os.path.join(D, "fd00xarmed_*.json")):
    m = re.match(r"fd00xarmed_(fd00\d)_([ABD])_s(\d+)\.json", os.path.basename(p))
    if not m:
        continue
    ds, arm, seed = m.group(1), m.group(2), int(m.group(3))
    with open(p, encoding="utf-8") as f:
        recs.setdefault(ds, {}).setdefault(arm, {})[seed] = json.load(f)


def infer_p(r):
    pr = r["primary"]
    R, P, F = pr["recall"], pr["precision"], pr["fpr"]
    if R <= 0 or P <= 0 or F <= 0:
        return None
    return 1.0 / (1.0 + (R * (1 - P)) / (P * F))


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), v.std(ddof=0)


print("=" * 100)
print("FD00x 全臂矩阵（P95 先验固定阈值）  AUC 为阈值无关量，优先用于臂间比较")
print("=" * 100)
print(f"{'ds':7s} {'arm':4s} {'n':>2s} {'AUC mean±sd':>17s} {'PR-AUC':>15s} {'F1':>15s} {'FPR':>15s} {'score':>15s}")
for ds in ("fd001", "fd003", "fd002", "fd004"):
    if ds not in recs:
        continue
    for arm in ("A", "D", "B"):
        if arm not in recs[ds]:
            continue
        rs = recs[ds][arm]
        auc = [r["primary"]["auc"] for r in rs.values()]
        pr = [r["primary"]["pr_auc"] for r in rs.values()]
        f1 = [r["primary"]["f1"] for r in rs.values()]
        fpr = [r["primary"]["fpr"] for r in rs.values()]
        sc = [r["primary"]["score"] for r in rs.values()]
        am, asd = ms(auc)
        print(f"{ds:7s} {arm:4s} {len(rs):2d} {am:8.4f}±{asd:.4f}  "
              f"{ms(pr)[0]:7.4f}±{ms(pr)[1]:.4f} {ms(f1)[0]:7.4f}±{ms(f1)[1]:.4f} "
              f"{ms(fpr)[0]:7.4f}±{ms(fpr)[1]:.4f} {ms(sc)[0]:7.4f}±{ms(sc)[1]:.4f}")

print()
print("=" * 100)
print("配对差 D − A（同种子），及与工况档数的关系")
print("=" * 100)
print(f"{'ds':7s} {'n_cond':>6s} {'n_pair':>6s} {'ΔAUC mean':>10s} {'逐种子 ΔAUC':>34s} {'同号':>6s}")
ncond = {"fd001": 1, "fd003": 1, "fd002": 6, "fd004": 6}
rows = []
for ds in ("fd001", "fd003", "fd002", "fd004"):
    if ds not in recs or "A" not in recs[ds] or "D" not in recs[ds]:
        continue
    common = sorted(set(recs[ds]["A"]) & set(recs[ds]["D"]))
    if not common:
        continue
    d = [recs[ds]["D"][s]["primary"]["auc"] - recs[ds]["A"][s]["primary"]["auc"] for s in common]
    sg = "全负" if all(x < 0 for x in d) else ("全正" if all(x > 0 for x in d) else "不一致")
    print(f"{ds:7s} {ncond[ds]:6d} {len(common):6d} {np.mean(d):+10.4f} "
          f"{'  '.join(f'{x:+.4f}' for x in d):>34s} {sg:>6s}")
    rows.append((ncond[ds], np.mean(d), ds))

print()
if len(rows) >= 3:
    single = [r for r in rows if r[0] == 1]
    multi = [r for r in rows if r[0] > 1]
    print(f"单工况组（n_cond=1）ΔAUC 均值 = {np.mean([r[1] for r in single]):+.4f}  ({len(single)} 数据集)")
    print(f"多工况组（n_cond=6）ΔAUC 均值 = {np.mean([r[1] for r in multi]):+.4f}  ({len(multi)} 数据集)  "
          f"逐集: {'  '.join(f'{r[2]} {r[1]:+.4f}' for r in multi)}")
    print("→ 若多工况组内部符号翻转，则'FiLM 增益随工况档数单调'不成立，需按数据集异质性解释。")
