#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_perunit_delta.py — 纯 CPU 只读分析（不训练、不占 GPU）

目的：T1 完成后，定位 G6/G7 相对 G1/G5 的增益（或损失）落在哪些机组，
回答"频率编码增益是否集中在少数机组"与"G7 的连续形状分量是否复用同一批机组"。

输入：/root/autodl-tmp/logs_results/ 下 f2c_G1_mean_*, f2c_G5_freq_*,
      t1_G6_concat_*, t1_G7_meanstd_* 的 json（只读）
输出：verify0_perunit_delta.json

约定：跨机组不合并算 AUC；所有 AUC 均为逐机组等权均值。
"""
import json
import os
import glob
import statistics as st

RES = "/root/autodl-tmp/logs_results"
ARMS = {
    "G1_mean": "f2c_G1_mean",
    "G5_freq": "f2c_G5_freq",
    "G6_concat": "t1_G6_concat",
    "G7_meanstd": "t1_G7_meanstd",
}
OUT = os.path.join(RES, "verify0_perunit_delta.json")


def load(prefix, ds):
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}_{ds}_s*.json")))
    rows = []
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if d.get("dataset") != ds:
            continue
        rows.append(d)
    return rows


def rank(vals):
    """average-rank，用于 Spearman"""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return None if den == 0 else num / den


def arm_summary(rows):
    if not rows:
        return None
    scores = [r["primary"]["score"] for r in rows]
    aucs = [r["primary"]["auc"] for r in rows]
    seed_units = [r.get("per_unit_auc") or {} for r in rows]
    common = set(seed_units[0])
    for su in seed_units[1:]:
        common &= set(su)
    per_unit = {u: st.mean(su[u] for su in seed_units) for u in sorted(common)}
    # 逐机组 seed 间标准差（衡量该机组判别的稳定性）
    per_unit_sd = {}
    if len(seed_units) > 1:
        for u in per_unit:
            sd = st.stdev([su[u] for su in seed_units])
            per_unit_sd[u] = round(sd, 4)
    return {
        "seeds": [r["seed"] for r in rows],
        "n_seeds": len(rows),
        "score_mean": round(st.mean(scores), 4),
        "score_sd": round(st.stdev(scores), 4) if len(scores) > 1 else 0.0,
        "score_per_seed": [round(s, 4) for s in scores],
        "auc_mean": round(st.mean(aucs), 4),
        "auc_sd": round(st.stdev(aucs), 4) if len(aucs) > 1 else 0.0,
        "per_unit_auc": per_unit,
        "per_unit_seed_sd": per_unit_sd,
    }


def delta_block(base, other, base_name, other_name):
    common = sorted(set(base["per_unit_auc"]) & set(other["per_unit_auc"]),
                    key=lambda x: int(x) if x.isdigit() else x)
    d = {u: round(other["per_unit_auc"][u] - base["per_unit_auc"][u], 4) for u in common}
    vals = [d[u] for u in common]
    n = len(vals)
    if n == 0:
        return None
    gain = [u for u in common if d[u] >= 0.05]
    loss = [u for u in common if d[u] <= -0.05]
    gain_big = [u for u in common if d[u] >= 0.10]
    loss_big = [u for u in common if d[u] <= -0.10]
    tops = sorted(common, key=lambda u: -d[u])[:8]
    bots = sorted(common, key=lambda u: d[u])[:8]
    return {
        "compare": f"{other_name}_minus_{base_name}",
        "n_units": n,
        "mean_delta": round(st.mean(vals), 4),
        "median_delta": round(st.median(vals), 4),
        "pos_units": sum(1 for v in vals if v > 0),
        "neg_units": sum(1 for v in vals if v < 0),
        "n_gain_ge_0.05": len(gain),
        "n_loss_le_-0.05": len(loss),
        "n_gain_ge_0.10": len(gain_big),
        "n_loss_le_-0.10": len(loss_big),
        "top_gain_units": [[u, d[u]] for u in tops],
        "top_loss_units": [[u, d[u]] for u in bots],
        "delta_by_unit": d,
    }


def main():
    out = {"script": "verify0_perunit_delta.py", "note": "纯CPU只读；AUC为逐机组等权，不跨机组合并",
           "datasets": {}}
    for ds in ["fd002", "fd004"]:
        summ = {}
        for name, pref in ARMS.items():
            summ[name] = arm_summary(load(pref, ds))
        blk = {"arms": {}, "deltas": {}, "spearman": {}}
        for name, s in summ.items():
            if s is None:
                blk["arms"][name] = None
                continue
            blk["arms"][name] = {k: v for k, v in s.items() if k != "per_unit_auc"}
            blk["arms"][name]["per_unit_auc"] = s["per_unit_auc"]
        pairs = [("G1_mean", "G5_freq"), ("G1_mean", "G6_concat"), ("G5_freq", "G6_concat"),
                 ("G1_mean", "G7_meanstd"), ("G5_freq", "G7_meanstd"), ("G6_concat", "G7_meanstd")]
        for base, other in pairs:
            if summ.get(base) and summ.get(other):
                d = delta_block(summ[base], summ[other], base, other)
                if d:
                    blk["deltas"][d["compare"]] = d
        # 两组 delta 的秩相关：增益是否落在同一批机组
        for a, b in [("G5_freq_minus_G1_mean", "G7_meanstd_minus_G1_mean"),
                     ("G5_freq_minus_G1_mean", "G6_concat_minus_G1_mean")]:
            if a in blk["deltas"] and b in blk["deltas"]:
                da, db = blk["deltas"][a]["delta_by_unit"], blk["deltas"][b]["delta_by_unit"]
                common = sorted(set(da) & set(db), key=lambda x: int(x) if x.isdigit() else x)
                rho = spearman([da[u] for u in common], [db[u] for u in common])
                blk["spearman"][f"{a} vs {b}"] = None if rho is None else round(rho, 3)
        out["datasets"][ds] = blk

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 控制台摘要
    for ds, blk in out["datasets"].items():
        print(f"== {ds} ==")
        for name, a in blk["arms"].items():
            if a:
                print(f"  {name:12} n={a['n_seeds']} score={a['score_mean']:.4f}±{a['score_sd']:.4f} auc={a['auc_mean']:.4f}")
        for k, d in blk["deltas"].items():
            print(f"  {k:28} meanΔ={d['mean_delta']:+.4f} medΔ={d['median_delta']:+.4f} "
                  f"+/-(units)={d['pos_units']}/{d['neg_units']} |Δ|>=0.05: {d['n_gain_ge_0.05']}/{d['n_loss_le_-0.05']}")
            print(f"      top+: " + ", ".join(f"{u}:{v:+.3f}" for u, v in d["top_gain_units"][:5]))
            print(f"      top-: " + ", ".join(f"{u}:{v:+.3f}" for u, v in d["top_loss_units"][:5]))
        for k, v in blk["spearman"].items():
            print(f"  rho {k} = {v}")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
