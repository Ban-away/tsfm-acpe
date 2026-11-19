#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_t5_jumprate: T5 —— 工况跳变率 / 机组寿命 与 FD00x 逐机组可检测性的秩相关。
纯 CPU 单核，只读已落盘 json 与 C-MAPSS 原始测试集，不训练、不改任何执行方文件。
判据（规划 §T5）：|rho|>=0.4 且 p<0.05 且跨 seed 方向一致 → 跳变率可作分层变量。
"""
import os
import re
import json
import glob
import statistics as st

import numpy as np

LR = "/root/autodl-tmp/logs_results"
DATA = "/root/autodl-tmp/data/C-MAPSS"
OUT = os.path.join(LR, "verify0_t5_jumprate.json")
ROUND = (0, 2, 0)          # 冻结口径 cond_key_round
DATASETS = ("fd002", "fd004")
ARMS = {
    "G1": "f2c_G1_mean_{ds}_s{s}.json",
    "G5": "f2c_G5_freq_{ds}_s{s}.json",
    "G6": "t1_G6_concat_{ds}_s{s}.json",
    "G7": "t1_G7_meanstd_{ds}_s{s}.json",
}
SEEDS = (42, 123, 456, 789, 2024)


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if n < 5:
        return float("nan"), float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    # 处理并列：取平均秩
    def rank_avg(a):
        order = np.argsort(a)
        r = np.empty(n, float)
        i = 0
        sa = a[order]
        while i < n:
            j = i
            while j + 1 < n and sa[j + 1] == sa[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    rx, ry = rank_avg(x), rank_avg(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    rho = float((rx * ry).sum() / den) if den > 0 else float("nan")
    # t 近似 p
    if n > 2 and abs(rho) < 1:
        t = rho * np.sqrt((n - 2) / (1 - rho ** 2))
        # 双尾 p（正态近似，n>100 足够）
        from math import erf, sqrt
        p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    else:
        p = 0.0
    return rho, float(p)


def load_ops(ds):
    path = os.path.join(DATA, "test_%s.txt" % ds.upper())
    arr = np.loadtxt(path)
    units = arr[:, 0].astype(int)
    cyc = arr[:, 1].astype(int)
    ops = arr[:, 2:5]
    out = {}
    for u in np.unique(units):
        m = units == u
        o = ops[m]
        c = cyc[m]
        idx = np.argsort(c)
        o = o[idx]
        key = np.stack([np.round(o[:, i], ROUND[i]) for i in range(3)], axis=1)
        chg = int((np.abs(np.diff(key, axis=0)).sum(axis=1) > 0).sum())
        n = len(c)
        out[int(u)] = {
            "n_cycles": n,
            "n_changes": chg,
            "n_segments": chg + 1,
            "jump_per_100": 100.0 * chg / max(n - 1, 1),
            "seg_per_100": 100.0 * (chg + 1) / max(n, 1),
            "n_unique_conds": int(len({tuple(r) for r in key.tolist()})),
        }
    return out


def load_per_unit(ds):
    """返回 {arm: {seed: {unit: auc}}}"""
    res = {}
    for arm, pat in ARMS.items():
        res[arm] = {}
        for s in SEEDS:
            p = os.path.join(LR, pat.format(ds=ds, s=s))
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding="utf-8"))
            pu = d.get("per_unit_auc") or {}
            clean = {}
            for k, v in pu.items():
                if v is None:
                    continue
                try:
                    clean[int(k)] = float(v)
                except (TypeError, ValueError):
                    continue
            if clean:
                res[arm][s] = clean
    return res


def main():
    report = {"experiment": "T5 工况跳变率/寿命 vs FD00x 逐机组可检测性（Spearman）",
              "round": ROUND, "datasets": {}, "note": "逐机组 AUC 来自 4 臂 × 5 seed，均值为跨臂跨 seed 平均；不做跨机组合并 AUC"}
    for ds in DATASETS:
        ops = load_ops(ds)
        pu = load_per_unit(ds)
        # 每机组跨臂跨 seed 平均 AUC
        acc = {}
        cnt = {}
        for arm, by_seed in pu.items():
            for s, d in by_seed.items():
                for u, a in d.items():
                    acc[u] = acc.get(u, 0.0) + a
                    cnt[u] = cnt.get(u, 0) + 1
        units = sorted(u for u in ops if u in acc and cnt.get(u, 0) >= 10)
        jump = [ops[u]["jump_per_100"] for u in units]
        segs = [ops[u]["seg_per_100"] for u in units]
        life = [ops[u]["n_cycles"] for u in units]
        ncond = [ops[u]["n_unique_conds"] for u in units]
        auc = [acc[u] / cnt[u] for u in units]

        rho_j, p_j = spearman(jump, auc)
        rho_s, p_s = spearman(segs, auc)
        rho_l, p_l = spearman(life, auc)
        rho_c, p_c = spearman(ncond, auc)

        # 逐 seed 一致性（用 G1 单臂，seed 分辨率最稳）
        per_seed = []
        ref_arm = "G1" if pu.get("G1") else list(pu.keys())[0]
        for s, d in sorted(pu[ref_arm].items()):
            us = [u for u in units if u in d]
            if len(us) < 20:
                continue
            r, p = spearman([ops[u]["jump_per_100"] for u in us], [d[u] for u in us])
            per_seed.append({"arm": ref_arm, "seed": s, "n": len(us), "rho_jump": round(r, 3), "p": round(p, 4)})

        below = sum(1 for a in auc if a < 0.5)
        report["datasets"][ds] = {
            "n_units": len(units),
            "n_units_total_in_file": len(ops),
            "arms_used": {a: sorted(v.keys()) for a, v in pu.items()},
            "auc_mean": round(st.mean(auc), 4),
            "auc_sd": round(st.pstdev(auc), 4),
            "n_units_auc_below_0.5": below,
            "jump_per_100": {"mean": round(st.mean(jump), 2), "median": round(st.median(jump), 2),
                             "min": round(min(jump), 2), "max": round(max(jump), 2)},
            "spearman": {
                "jump_vs_auc": {"rho": round(rho_j, 3), "p": p_j},
                "seg_ratio_vs_auc": {"rho": round(rho_s, 3), "p": p_s},
                "lifetime_vs_auc": {"rho": round(rho_l, 3), "p": p_l},
                "n_unique_conds_vs_auc": {"rho": round(rho_c, 3), "p": p_c},
            },
            "per_seed_jump": per_seed,
            "points": [{"unit": u, "jump": round(ops[u]["jump_per_100"], 2),
                        "life": ops[u]["n_cycles"], "nconds": ops[u]["n_unique_conds"],
                        "auc": round(acc[u] / cnt[u], 4)} for u in units],
        }
        # 判据
        d_ok = abs(rho_j) >= 0.4 and p_j < 0.05
        same_dir = all((x["rho_jump"] > 0) == (rho_j > 0) for x in per_seed) if per_seed else None
        report["datasets"][ds]["verdict"] = {
            "jump_criterion_met": bool(d_ok),
            "direction_consistent_across_seeds": same_dir,
            "conclusion": ("跳变率可作分层变量" if (d_ok and same_dir)
                           else "跳变率不足以解释逐机组异质性 → 归因机组级随机效应"),
        }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for ds, r in report["datasets"].items():
        print("== %s  units=%d  auc=%.3f±%.3f  below0.5=%d  jump/100cyc median=%.2f" % (
            ds, r["n_units"], r["auc_mean"], r["auc_sd"], r["n_units_auc_below_0.5"],
            r["jump_per_100"]["median"]))
        for k, v in r["spearman"].items():
            print("   %-24s rho=%+.3f p=%.2e" % (k, v["rho"], v["p"]))
        print("   per-seed:", [(x["seed"], x["rho_jump"]) for x in r["per_seed_jump"]])
        print("   verdict:", r["verdict"])
    print("OUT:", OUT)


if __name__ == "__main__":
    main()
