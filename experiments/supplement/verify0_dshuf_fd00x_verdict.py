# -*- coding: utf-8 -*-
"""verify0_dshuf_fd00x_verdict.py — FD00x armed 管线 D-shuf 条件打乱对照的配对裁决。

读取 fd00xarmed_{ds}_{arm}_{seed}.json（primary.auc），对 Dshuf−D 做逐种子配对
差 + 单样本 t 检验（零假设：条件打乱无影响）。同时报告 Dshuf−A 与各臂均值。
裁决判据（预注册）：
  - FD004：Dshuf−D 4/4 为负 → "正确条件优于错条件"仅在 FD004 成立
  - FD002：方向反转（Dshuf > D）→ "错条件=主动噪声"禁作跨数据集通则
零算力：仅读本地 JSON，不访问服务器。
"""
import json, math, os, sys, statistics

BASE = os.environ.get(
    "FMIX_DIR",
    r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项",
)
SEEDS = ["s42", "s123", "s456", "s789"]
DATASETS = ["fd002", "fd004"]


def paired_t(diffs):
    n = len(diffs)
    m = statistics.mean(diffs)
    if n < 2:
        return m, float("nan"), float("nan"), n
    sd = statistics.stdev(diffs)  # ddof=1（配对检验惯例）
    if sd == 0:
        return m, float("inf"), 0.0, n
    t = m / (sd / math.sqrt(n))
    # 双侧 p，df=n-1，用正态近似即可（n<=4 报告中注明近似）
    z = abs(t)
    p = 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
    return m, t, p, n


def load(ds, arm):
    out = {}
    for s in SEEDS:
        f = os.path.join(BASE, "fd00xarmed_%s_%s_%s.json" % (ds, arm, s))
        if os.path.exists(f):
            j = json.load(open(f, encoding="utf-8"))
            out[s] = j["primary"]["auc"]
    return out


def summarize(vals):
    xs = list(vals.values())
    return {
        "n": len(xs),
        "auc_mean": round(statistics.mean(xs), 4) if xs else None,
        "auc_sd0": round(statistics.pstdev(xs), 4) if len(xs) > 1 else 0.0,
        "per_seed": {k: round(v, 4) for k, v in sorted(vals.items())},
    }


def main():
    res = {}
    for ds in DATASETS:
        arms = {a: load(ds, a) for a in ["D", "Dshuf", "A", "B"]}
        common = sorted(set(arms["D"]) & set(arms["Dshuf"]))
        d_pair = [arms["Dshuf"][s] - arms["D"][s] for s in common]
        m, t, p, n = paired_t(d_pair)
        ca = sorted(set(arms["Dshuf"]) & set(arms["A"]))
        d_vs_a = [arms["Dshuf"][s] - arms["A"][s] for s in ca]
        ma, ta, pa, na = paired_t(d_vs_a)
        res[ds] = {
            "arms": {a: summarize(v) for a, v in arms.items()},
            "pair_Dshuf_minus_D": {
                "n": n,
                "per_seed_diff": {s: round(arms["Dshuf"][s] - arms["D"][s], 4) for s in common},
                "mean": round(m, 4),
                "t": round(t, 3) if t == t else None,
                "p_normal_approx": round(p, 4) if p == p else None,
                "n_positive": sum(1 for d in d_pair if d > 0),
                "n_negative": sum(1 for d in d_pair if d < 0),
            },
            "pair_Dshuf_minus_A": {
                "n": na,
                "mean": round(ma, 4),
                "n_positive": sum(1 for d in d_vs_a if d > 0),
                "n_negative": sum(1 for d in d_vs_a if d < 0),
            },
            "verdict": (
                "dshuf_below_D_condition_info_helps" if m < 0 and all(d < 0 for d in d_pair)
                else ("reversal_dshuf_above_D" if m > 0 else "mixed")
            ),
        }
    out = {
        "script": "verify0_dshuf_fd00x_verdict.py",
        "metric": "primary.auc (armed pipeline, engine_disjoint_65_35, P95 a-priori)",
        "caveats": [
            "FD00x score 口径与 DS02 paper-5 不可比，一律用 AUC 裁决",
            "配对检验 n<=4，p 为正态近似，仅作方向性证据",
            "禁止跨数据集比高度（患病率不同）",
        ],
        "datasets": res,
    }
    dst = os.path.join(BASE, "verify0_dshuf_fd00x_verdict.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved:", dst)


if __name__ == "__main__":
    main()
