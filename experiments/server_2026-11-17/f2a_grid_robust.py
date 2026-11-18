# -*- coding: utf-8 -*-
"""
F2a-v3：DS02 工况格粒度鲁棒性（缺口 b，零训练）。

问题：F2a v2 只用了 alt/Mach 的 3x3 分格，且已证明格边界来源（pooled vs train
分位）会改变结论基数（u14 J_max=0 退出）。本脚本把格数作为参数扫
2x2 / 3x3 / 4x4，检验"纯窗 vs 混窗 ΔFPR"的方向与量级是否随粒度漂移——
若方向恒定，则 F2a 结论不依赖任意选择的 3x3；若翻转，须在论文中报告。

口径完全沿用 f2a_stratify_v2.py：
  - 纯窗 J_w=0（窗内 alt/Mach 格码无切换），混窗 J_w>=1
  - theta = 机组内纯窗负样本 P99（transductive，描述性）
  - FPR = 超阈窗数 / 负样本窗数（附超阈窗数避免量化伪精度）
  - sd 一律报 ddof=0 与 ddof=1

用法（在服务器 /root/autodl-tmp 下）：
  python f2a_grid_robust.py --h5 data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5 \
      --npz_dir logs_results/E3_工况处理四臂 --grid 3 --edge_source train \
      --out logs_results/f2a_grid_g3_train.json
"""
import argparse
import glob
import json
import os

import numpy as np


def rank_auc(score, label):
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


def window_switch_count(W_unit, n_win, edges, cols=(0, 1), win=60):
    """按 alt/Mach 的 g x g 格计算每窗工况切换数 J_w（g = len(edges[0]) + 1）"""
    g = len(edges[0]) + 1
    w = W_unit[: n_win * win].reshape(n_win, win, W_unit.shape[1])
    code = np.zeros((n_win, win), dtype=int)
    for i, c in enumerate(cols):
        code = code * g + np.digitize(w[:, :, c], edges[i])
    return (np.diff(code, axis=1) != 0).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--grid", type=int, default=3, choices=[2, 3, 4])
    ap.add_argument("--win", type=int, default=60)
    ap.add_argument("--edge_source", default="pooled", choices=["pooled", "train"])
    ap.add_argument("--holdout_units", default="11,14,15,20")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import h5py

    g = args.grid
    pcts = [k * 100.0 / g for k in range(1, g)]

    with h5py.File(args.h5, "r") as f:
        W_dev = f["W_dev"][:]
        W_test = f["W_test"][:]
        A_dev = f["A_dev"][:]
        A_test = f["A_test"][:]
        wname = [x.decode() for x in f["W_var"][:]]
    assert wname == ["alt", "Mach", "TRA", "T2"], wname

    W_all = np.vstack([W_dev, W_test])
    unit = np.vstack([A_dev, A_test])[:, 0].astype(int)
    hold = [int(x) for x in args.holdout_units.split(",") if x.strip()]

    if args.edge_source == "pooled":
        base = W_all
    else:  # train：dev 中剔除 holdout 机组
        base = W_dev[~np.isin(A_dev[:, 0].astype(int), hold)]

    edges = [np.percentile(base[:, c], pcts) for c in (0, 1)]
    edge_meta = dict(
        edge_source=args.edge_source,
        grid=f"{g}x{g}",
        n_rows_used=int(base.shape[0]),
        cols=[wname[0], wname[1]],
        edges={wname[c]: [float(x) for x in edges[i]] for i, c in enumerate((0, 1))},
        note="bin index = np.digitize(w, edges)；两列各 %d 箱 → %d 个工况格" % (g, g * g),
    )

    results = {}
    for path in sorted(glob.glob(os.path.join(args.npz_dir, "raw_scores_*_seed*.npz"))):
        base_name = os.path.basename(path).replace("raw_scores_", "").replace(".npz", "")
        arm_seed = base_name.split("_seed")
        arm = arm_seed[0]
        seed_tag = arm_seed[1]  # 形如 "42" 或 "42_fixed99"
        d = np.load(path, allow_pickle=True)
        units = sorted(int(k.split("_")[1]) for k in d.files if k.startswith("scores_"))

        per_unit = {}
        for u in units:
            sc = d[f"scores_{u}"].astype(float)
            lb = d[f"labels_{u}"].astype(int)
            n_win = len(sc)
            J = window_switch_count(W_all[unit == u], n_win, edges, win=args.win)
            assert len(J) == n_win, (u, len(J), n_win)

            pure = J == 0
            mixed = ~pure
            neg = lb == 0
            if neg[pure].sum() == 0 or neg[mixed].sum() == 0:
                continue
            theta = np.percentile(sc[pure & neg], 99)

            def fpr_stat(mask):
                m = mask & neg
                if not m.sum():
                    return float("nan"), 0, 0
                n_above = int((sc[m] > theta).sum())
                return float(n_above / m.sum()), n_above, int(m.sum())

            fpr_p, ab_p, n_p = fpr_stat(pure)
            fpr_m, ab_m, n_m = fpr_stat(mixed)
            per_unit[u] = dict(
                n_win=n_win,
                n_pure=int(pure.sum()),
                n_mixed=int(mixed.sum()),
                theta=float(theta),
                auc_pure=rank_auc(sc[pure], lb[pure]),
                auc_mixed=rank_auc(sc[mixed], lb[mixed]) if mixed.sum() else float("nan"),
                fpr_pure=fpr_p, n_above_pure=ab_p, n_neg_pure=n_p,
                fpr_mixed=fpr_m, n_above_mixed=ab_m, n_neg_mixed=n_m,
                dfpr=fpr_m - fpr_p,
            )

        valid = {u: v for u, v in per_unit.items()
                 if not np.isnan(v["dfpr"]) and v["n_pure"] > 0 and v["n_mixed"] > 0}
        if not valid:
            continue
        vals = [v["dfpr"] for v in valid.values()]
        results[base_name] = dict(
            arm=arm, seed_tag=seed_tag,
            per_unit=per_unit,
            mean_dfpr=float(np.mean(vals)),
            sd_ddof0=float(np.std(vals, ddof=0)),
            n_units=len(valid),
            n_units_positive=int(sum(1 for v in vals if v > 0)),
            n_units_negative=int(sum(1 for v in vals if v < 0)),
        )

    summary = {}
    # 仅按 best 口径（seed_tag 无 _fixed99 后缀）汇总；fixed99 单列
    for scope, filt in [("best", lambda t: "_" not in t),
                        ("fixed99", lambda t: t.endswith("_fixed99"))]:
        for arm in sorted({v["arm"] for v in results.values() if filt(v["seed_tag"])}):
            runs = [v for v in results.values()
                    if v["arm"] == arm and filt(v["seed_tag"])]
            if not runs:
                continue
            vals = [r["mean_dfpr"] for r in runs]
            summary[f"{scope}:{arm}"] = dict(
                n_seeds=len(runs),
                mean_dfpr=float(np.mean(vals)),
                sd_ddof0=float(np.std(vals, ddof=0)),
                sd_ddof1=float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
                n_units_positive_per_seed=[r["n_units_positive"] for r in runs],
                n_units_negative_per_seed=[r["n_units_negative"] for r in runs],
                per_seed=[float(x) for x in vals],
            )

    out = dict(
        script="f2a_grid_robust.py",
        strata_def="J_w=0 -> Pure; J_w>=1 -> Mixed; bin=alt/Mach %dx%d" % (g, g),
        theta_def="within-unit P99 of pure-window negatives (descriptive, transductive)",
        grid=args.grid, edge_source=args.edge_source,
        bin_edges=edge_meta,
        runs=results, summary=summary,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print(f"grid={g}x{g}  edge_source={args.edge_source}  edges={edge_meta['edges']}")
    for a, s in summary.items():
        print(f"  {a:<18} n={s['n_seeds']}  ΔFPR={s['mean_dfpr'] * 100:+.3f}pp ± "
              f"{s['sd_ddof0'] * 100:.3f}(ddof0)  正机组/seed={s['n_units_positive_per_seed']}"
              f" 负机组/seed={s['n_units_negative_per_seed']}")
    print(f"\n已写出 {args.out}")


if __name__ == "__main__":
    main()
