# -*- coding: utf-8 -*-
"""
C8：FD004 "不可分机组"分数校准检验（零训练，CPU 10 min）。

命题：FD00x 上 11–18% 机组 AUC<0.5，是特征层不可分，还是分数尺度问题。
判别：对 fd004_attr_v2 npz 的逐机组分数做三种校准后重算 AUC：
  1. raw    —— 原始分数（对照）
  2. zscore —— 机组内 z-score（线性单调，理论上不改 AUC，作 sanity check）
  3. rank   —— 机组内分位映射（rank/ECDF，非线性单调，也不改 AUC……）
  注意：AUC 对任何单调变换不变！所以 zscore/rank 两种校准的 AUC 与 raw
  逐位相同——这是 C8 的关键洞察：**任何机组内单调校准都不可能救回 AUC<0.5
  的机组**。因此 C8 的真正判别对象只剩"跨机组共享变换"：
  4. global_z —— 用全体负样本（跨机组合并）拟合的仿射变换（如全局 min-max
     或全局中位/IQR），这是部署中唯一现实的"分数校准"。
判据（预注册）：global_z 后不可分机组（AUC<0.5）数下降 <20% → 特征层不可分
  （强化"数据属性"结论）；下降 >50% → 此前结论有误，需改写。

另报：val_scores 全局 P95/P99 阈值与机组内 P95/P99 阈值下，逐机组 FPR 的
离散度（IQR），量化"阈值口径"对不可分性的影响。

用法（服务器 /root/autodl-tmp）：
  python verify0_c8_fd004_calib.py --npz_dir logs_results --out logs_results/c8_fd004_calib.json
"""
import argparse
import glob
import json
import os

import numpy as np


def rank_auc(score, label):
    """秩和 AUC（Mann-Whitney，正确实现：平均秩 + 1-based 校正）"""
    label = np.asarray(label).astype(int)
    n1 = int(label.sum())
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    s = np.asarray(score, dtype=float)
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    lower = upper - cnt + 1
    avg_rank = (upper + lower) / 2.0
    r = avg_rank[inv]
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--npz_glob", default="fd004_attr_v2_s*.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = {}
    for path in sorted(glob.glob(os.path.join(args.npz_dir, args.npz_glob))):
        name = os.path.basename(path)
        d = np.load(path, allow_pickle=True)
        sc_all = d["scores"].astype(float)
        lb_all = d["labels"].astype(int)
        eng_all = d["engines"].astype(int)

        # 全局（跨机组合并负样本）仿射校准：全局中位/IQR
        neg = lb_all == 0
        med = np.median(sc_all[neg])
        iqr = np.percentile(sc_all[neg], 75) - np.percentile(sc_all[neg], 25)
        sc_gz = (sc_all - med) / (iqr if iqr > 0 else 1.0)

        variants = {"raw": sc_all, "zscore_within": None,
                    "rank_within": None, "global_z": sc_gz}
        per_variant = {}
        for vn, sv in variants.items():
            aucs = {}
            for u in np.unique(eng_all):
                m = eng_all == u
                if vn == "zscore_within":
                    su = sc_all[m]
                    sd = su.std()
                    su = (su - su.mean()) / (sd if sd > 0 else 1.0)
                elif vn == "rank_within":
                    su = sc_all[m]
                    order = np.argsort(np.argsort(su))
                    su = order.astype(float) / (len(su) - 1 if len(su) > 1 else 1.0)
                else:
                    su = sv[m]
                aucs[int(u)] = rank_auc(su, lb_all[m])
            vals = [v for v in aucs.values() if not np.isnan(v)]
            n_insep = int(sum(1 for v in vals if v < 0.5))
            per_variant[vn] = dict(
                per_unit_auc={str(k): round(v, 4) for k, v in aucs.items()},
                n_units=len(vals),
                n_inseparable=n_insep,
                inseparable_ratio=round(n_insep / len(vals), 4),
                mean_auc=round(float(np.nanmean(vals)), 4),
            )
        results[name] = per_variant

    # 跨种子汇总：各变体的不可分机组数
    summary = {}
    for vn in ["raw", "zscore_within", "rank_within", "global_z"]:
        counts = [r[vn]["n_inseparable"] for r in results.values()]
        means = [r[vn]["mean_auc"] for r in results.values()]
        summary[vn] = dict(
            n_inseparable_per_seed=counts,
            mean_auc_per_seed=[round(m, 4) for m in means],
        )
    raw_c = np.array(summary["raw"]["n_inseparable_per_seed"], dtype=float)
    gz_c = np.array(summary["global_z"]["n_inseparable_per_seed"], dtype=float)
    reduction = (raw_c - gz_c) / np.maximum(raw_c, 1)
    verdict = ("feature-level inseparable" if reduction.mean() < 0.2
               else "score-scale issue (rewrite conclusion)" if reduction.mean() > 0.5
               else "mixed")

    out = dict(
        script="verify0_c8_fd004_calib.py",
        key_insight="within-unit monotone calibration (zscore/rank) cannot "
                    "change per-unit AUC by construction; only cross-unit "
                    "shared affine calibration (global_z) is testable",
        threshold_note="FD00x 主协议 P95/机组内；此处仅比较校准前后 AUC",
        verdict=verdict,
        mean_insep_reduction=round(float(reduction.mean()), 4),
        summary=summary, runs=results,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print("C8 FD004 分数校准：不可分机组（AUC<0.5）数")
    for vn, s in summary.items():
        print(f"  {vn:<14} per-seed={s['n_inseparable_per_seed']}"
              f"  meanAUC={np.mean(s['mean_auc_per_seed']):.4f}")
    print(f"  global_z 相对 raw 的不可分机组降幅 = {out['mean_insep_reduction']:.1%}")
    print(f"  判定（预注册）: {verdict}")
    print(f"\n已写出 {args.out}")


if __name__ == "__main__":
    main()
