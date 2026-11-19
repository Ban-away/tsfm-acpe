#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_condnorm_3seed.py
三 seed 配对复核：GLOBAL vs COND 归一化下 G1/G5 的绝对表现与 G5-G1 差。
纯 CPU 只读分析，输入为本地 logs_results 同步副本。输出 verify0_condnorm_3seed.json。
"""
import json, os, glob, statistics as st

BASE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["G1_mean", "G5_freq"]
DS = ["fd002", "fd004"]


def load(arm, ds, seed, cond):
    suffix = "_cond" if cond else ""
    p = os.path.join(BASE, f"f2c_{arm}_{ds}_s{seed}{suffix}.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    pr = d.get("primary", {})
    tf = d.get("threshold_free", {})
    at = d.get("all_thresholds") or {}
    oracle = max(at.values(), key=lambda v: v.get("score", -1)) if at else None
    return {
        "score": pr.get("score"),
        "auc_eq": tf.get("auc_equal_weight", pr.get("auc")),
        "f1": pr.get("f1"),
        "recall": pr.get("recall"),
        "fpr": pr.get("fpr"),
        "score_oracle": oracle.get("score") if oracle else None,
        "per_unit": d.get("per_unit_auc", {}),
    }


def paired(arm, ds):
    rows = []
    for seed in [42, 123, 456, 789, 2024]:
        g = load(arm, ds, seed, False)
        c = load(arm, ds, seed, True)
        if g is None or c is None:
            continue
        rows.append({
            "seed": seed,
            "global": g, "cond": c,
            "d_score": round(c["score"] - g["score"], 4),
            "d_auc": round(c["auc_eq"] - g["auc_eq"], 4),
            "d_score_oracle": (round(c["score_oracle"] - g["score_oracle"], 4)
                               if c["score_oracle"] is not None and g["score_oracle"] is not None else None),
        })
    return rows


def agg(rows, key):
    vals = [r[key] for r in rows]
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean": round(st.mean(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "n_pos": sum(1 for v in vals if v > 0),
        "values": vals,
    }


def per_unit_shift(rows):
    """跨 seed 平均的逐机组 AUC 变化（仅取两 regime 均有的机组）"""
    if not rows:
        return None
    acc = {}
    for r in rows:
        for u, v in r["cond"]["per_unit"].items():
            gv = r["global"]["per_unit"].get(u)
            if gv is None:
                continue
            acc.setdefault(u, []).append(v - gv)
    diffs = {u: st.mean(v) for u, v in acc.items()}
    ups = sorted([(u, d) for u, d in diffs.items() if d >= 0.05], key=lambda x: -x[1])
    dns = sorted([(u, d) for u, d in diffs.items() if d <= -0.05], key=lambda x: x[1])
    return {
        "n_units": len(diffs),
        "mean_shift": round(st.mean(diffs.values()), 4),
        "n_up_gt005": len(ups), "n_dn_lt005": len(dns),
        "top_up": [[u, round(d, 3)] for u, d in ups[:6]],
        "top_dn": [[u, round(d, 3)] for u, d in dns[:6]],
    }


out = {"note": "COND(z-score per alt×Mach cell) minus GLOBAL; paired same-seed; score=(F1+recall+PR-AUC? )as protocol",
       "cells": {}}

for arm in ARMS:
    for ds in DS:
        rows = paired(arm, ds)
        cell = {"n_pairs": len(rows), "seeds": [r["seed"] for r in rows],
                "delta_score": agg(rows, "d_score"),
                "delta_auc": agg(rows, "d_auc"),
                "delta_score_oracle": agg([r for r in rows if r.get("d_score_oracle") is not None], "d_score_oracle"),
                "global_score_mean": round(st.mean([r["global"]["score"] for r in rows]), 4) if rows else None,
                "cond_score_mean": round(st.mean([r["cond"]["score"] for r in rows]), 4) if rows else None,
                "global_auc_mean": round(st.mean([r["global"]["auc_eq"] for r in rows]), 4) if rows else None,
                "cond_auc_mean": round(st.mean([r["cond"]["auc_eq"] for r in rows]), 4) if rows else None,
                "per_seed": [{"seed": r["seed"], "g_score": r["global"]["score"], "c_score": r["cond"]["score"],
                              "g_auc": r["global"]["auc_eq"], "c_auc": r["cond"]["auc_eq"],
                              "d_score": r["d_score"], "d_auc": r["d_auc"]} for r in rows],
                "per_unit_shift": per_unit_shift(rows)}
        out["cells"][f"{arm}|{ds}"] = cell

# G5 - G1 差在两种 regime 下的对比（同 dataset、同 seed 配对）
out["gain_collapse"] = {}
for ds in DS:
    g1 = {r["seed"]: r for r in paired("G1_mean", ds)}
    g5 = {r["seed"]: r for r in paired("G5_freq", ds)}
    common = sorted(set(g1) & set(g5))
    det = []
    for s in common:
        det.append({
            "seed": s,
            "gain_global_score": round(g5[s]["global"]["score"] - g1[s]["global"]["score"], 4),
            "gain_cond_score": round(g5[s]["cond"]["score"] - g1[s]["cond"]["score"], 4),
            "gain_global_auc": round(g5[s]["global"]["auc_eq"] - g1[s]["global"]["auc_eq"], 4),
            "gain_cond_auc": round(g5[s]["cond"]["auc_eq"] - g1[s]["cond"]["auc_eq"], 4),
        })
    out["gain_collapse"][ds] = {
        "n_seeds": len(common),
        "mean_gain_global_score": round(st.mean([d["gain_global_score"] for d in det]), 4) if det else None,
        "mean_gain_cond_score": round(st.mean([d["gain_cond_score"] for d in det]), 4) if det else None,
        "mean_gain_global_auc": round(st.mean([d["gain_global_auc"] for d in det]), 4) if det else None,
        "mean_gain_cond_auc": round(st.mean([d["gain_cond_auc"] for d in det]), 4) if det else None,
        "per_seed": det,
    }

dst = os.path.join(BASE, "verify0_condnorm_3seed.json")
with open(dst, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# 控制台摘要
for k, c in out["cells"].items():
    ds_, dc = c["delta_score"], c["delta_auc"]
    do = c.get("delta_score_oracle")
    print(f"{k:20s} n={c['n_pairs']} G={c['global_score_mean']} C={c['cond_score_mean']} "
          f"dScore={ds_['mean'] if ds_ else None} dAUC={dc['mean'] if dc else None} "
          f"dScoreOracle={do['mean'] if do else None} "
          f"up={ds_['n_pos'] if ds_ else 0}/{c['n_pairs']}")
print("---gain G5-G1---")
for ds, g in out["gain_collapse"].items():
    print(f"{ds}: n={g['n_seeds']} global={g['mean_gain_global_score']} cond={g['mean_gain_cond_score']} "
          f"| AUC global={g['mean_gain_global_auc']} cond={g['mean_gain_cond_auc']}")
print("saved:", dst)
