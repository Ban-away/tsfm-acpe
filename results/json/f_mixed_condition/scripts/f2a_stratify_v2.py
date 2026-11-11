# -*- coding: utf-8 -*-
"""
F2a v2：DS02 窗口纯度分层复评（分箱边界改为训练集分位；补报超阈窗数；输出 bin_edges.json）

相对 v1 的三处改动：
  1. 分箱边界 --edge_source：train（默认，训练机组分位）/ dev / pooled，并把边界写入 bin_edges.json
  2. 逐机组 FPR 同时报"超阈窗数 / 负样本窗数"，避免 0.5-0.7pp 量化步长下的伪精度
  3. run 级与汇总级同时给 sd(ddof=0) 与 sd(ddof=1)

用法：
  python f2a_stratify_v2.py --h5 <DS02-006.h5> --npz_dir <E3_工况处理四臂> \
      --edge_source train --out f2a_ds02_strata_train.json --edges_out bin_edges.json
"""
import argparse
import glob
import json
import os

import numpy as np


def rank_auc(score, label):
    """Mann-Whitney 秩和 AUC；某类缺失返回 nan（不得插补）"""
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


def window_switch_count(W_unit, n_win, bin_edges, cols=(0, 1), win=60):
    """按 alt/Mach 的 3x3 箱计算每窗工况切换数 J_w"""
    w = W_unit[: n_win * win].reshape(n_win, win, W_unit.shape[1])
    code = np.zeros((n_win, win), dtype=int)
    for i, c in enumerate(cols):
        code = code * 3 + np.digitize(w[:, :, c], bin_edges[i])
    return (np.diff(code, axis=1) != 0).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--win", type=int, default=60)
    ap.add_argument("--edge_source", default="train", choices=["train", "dev", "pooled"])
    ap.add_argument("--holdout_units", default="11,14,15,20",
                    help="出现在 npz 中的机组；计算 train 分位时把它们从 dev 中剔除")
    ap.add_argument("--out", default="f2a_ds02_strata_v2.json")
    ap.add_argument("--edges_out", default="bin_edges.json")
    args = ap.parse_args()

    import h5py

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
    elif args.edge_source == "dev":
        base = W_dev
    else:  # train：dev 中剔除 holdout 机组
        base = W_dev[~np.isin(A_dev[:, 0].astype(int), hold)]

    edges = [np.percentile(base[:, c], [100 / 3, 200 / 3]) for c in (0, 1)]
    edge_meta = dict(
        edge_source=args.edge_source,
        n_rows_used=int(base.shape[0]),
        units_used=sorted(set(np.unique(
            (A_dev if args.edge_source != "pooled" else np.vstack([A_dev, A_test]))[:, 0].astype(int)
        ).tolist())) if args.edge_source == "dev" else (
            sorted(set(A_dev[~np.isin(A_dev[:, 0].astype(int), hold), 0].astype(int).tolist()))
            if args.edge_source == "train" else "all"),
        cols=[wname[0], wname[1]],
        edges={wname[c]: [float(x) for x in edges[i]] for i, c in enumerate((0, 1))},
        note="bin index = np.digitize(w, edges)；两列各 3 箱 → 3x3=9 个工况格",
    )

    results = {}
    for path in sorted(glob.glob(os.path.join(args.npz_dir, "raw_scores_*_seed*.npz"))):
        arm = os.path.basename(path).split("_seed")[0].replace("raw_scores_", "")
        seed = os.path.basename(path).split("_seed")[1].replace(".npz", "")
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
            if neg[pure].sum() == 0:
                continue
            theta = np.percentile(sc[pure & neg], 99)  # 机组内、纯窗负样本 P99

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
                pure_ratio=float(pure.mean()),
                abnormal_rate_pure=float(lb[pure].mean()),
                abnormal_rate_mixed=float(lb[mixed].mean()) if mixed.sum() else float("nan"),
                theta=float(theta),
                J_median=float(np.median(J)),
                J_p90=float(np.percentile(J, 90)),
                J_max=int(J.max()),
                auc_pure=rank_auc(sc[pure], lb[pure]),
                auc_mixed=rank_auc(sc[mixed], lb[mixed]) if mixed.sum() else float("nan"),
                fpr_pure=fpr_p, n_above_pure=ab_p, n_neg_pure=n_p,
                fpr_mixed=fpr_m, n_above_mixed=ab_m, n_neg_mixed=n_m,
                dfpr=fpr_m - fpr_p if mixed.sum() else float("nan"),
            )

        valid = {u: v for u, v in per_unit.items() if not np.isnan(v["dfpr"])}
        results[f"{arm}_s{seed}"] = dict(
            arm=arm,
            seed=seed,
            per_unit=per_unit,
            pooled_n_pure=int(sum(v["n_pure"] for v in per_unit.values())),
            pooled_n_mixed=int(sum(v["n_mixed"] for v in per_unit.values())),
            mean_dfpr=float(np.mean([v["dfpr"] for v in valid.values()])) if valid else float("nan"),
            n_units=len(valid),
            n_units_positive=int(sum(1 for v in valid.values() if v["dfpr"] > 0)),
            mean_pure_ratio_equweighted=float(np.mean([v["pure_ratio"] for v in per_unit.values()])),
        )

    summary = {}
    for arm in sorted({v["arm"] for v in results.values()}):
        runs = [v for v in results.values() if v["arm"] == arm]
        vals = [r["mean_dfpr"] for r in runs]
        summary[arm] = dict(
            n_seeds=len(runs),
            mean_dfpr_across_seeds=float(np.mean(vals)),
            sd_ddof0=float(np.std(vals, ddof=0)),
            sd_ddof1=float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
            seeds=[r["seed"] for r in runs],
            per_seed=[float(x) for x in vals],
            n_units_positive_per_seed=[r["n_units_positive"] for r in runs],
        )

    out = dict(
        strata_def="J_w=0 -> Pure; J_w>=1 -> Mixed; bin=alt/Mach 3x3",
        theta_def="within-unit P99 of pure-window negatives (descriptive, transductive)",
        edge_source=args.edge_source,
        bin_edges=edge_meta,
        runs=results,
        summary=summary,
    )

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    with open(args.edges_out, "w", encoding="utf-8") as fh:
        json.dump(edge_meta, fh, ensure_ascii=False, indent=1)

    print(f"edge_source = {args.edge_source}   edges = {edge_meta['edges']}")
    print(f"{'arm':<12}{'seed':<7}{'pure%':>7}{'DFPR(M-P)pp':>13}{'units+':>8}  per-unit ΔFPR (pp)")
    for k, v in results.items():
        pu = v["per_unit"]
        pr = v["mean_pure_ratio_equweighted"]
        ds = " ".join(f"u{u}:{x['dfpr'] * 100:+.2f}" for u, x in pu.items())
        print(f"{v['arm']:<12}{v['seed']:<7}{pr * 100:>6.2f}%{v['mean_dfpr'] * 100:>+13.2f}"
              f"{v['n_units_positive']:>4}/{v['n_units']}  {ds}")
    print("\n按臂汇总 mean ΔFPR（pp，跨种子）:")
    for a, s in summary.items():
        print(f"  {a:<12} n={s['n_seeds']}  {s['mean_dfpr_across_seeds'] * 100:+.3f} ± "
              f"{s['sd_ddof0'] * 100:.3f}(ddof0) / {s['sd_ddof1'] * 100:.3f}(ddof1)  "
              f"正机组 per seed={s['n_units_positive_per_seed']}")
    print(f"\n已写出 {args.out} 与 {args.edges_out}")


if __name__ == "__main__":
    main()
