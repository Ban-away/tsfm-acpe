"""
C17：混合度连续分层曲线（DS02，零训练）

问题：现有的纯/混二值分层只能回答"有没有影响"，不能回答"混合到什么程度开始退化"。
做法：按窗内工况格数 k（= J_w + 1，J 为窗内 alt/Mach 格切换次数）分层，
      k = 1（纯）、2、3、4+，逐层计算 AUC / det@θ / FPR@θ。
口径：与 F2a 完全一致 —— 3x3 格、train 分位边界、θ = 机组内纯窗负样本 P99（transductive，描述性）。

用法：
  python c17_k_strata.py --h5 <DS02-006.h5> --npz_dir <E3_工况处理四臂> \
      --edges bin_edges.json --out c17_k_strata.json
"""
import argparse, glob, json, os
import numpy as np


def rank_auc(score, label):
    """Mann-Whitney AUC（含并列平均秩）"""
    label = np.asarray(label).astype(int)
    n1, n0 = int((label == 1).sum()), int((label == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    s = np.asarray(score, dtype=float)
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    lower = upper - cnt + 1
    avg_rank = (upper + lower) / 2.0
    r = avg_rank[inv]
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def window_k(W_unit, n_win, bin_edges, cols=(0, 1), win=60):
    """每窗工况格数 k = 切换次数 + 1"""
    w = W_unit[: n_win * win].reshape(n_win, win, W_unit.shape[1])
    code = np.zeros((n_win, win), dtype=int)
    for i, c in enumerate(cols):
        code = code * 3 + np.digitize(w[:, :, c], bin_edges[i])
    J = (np.diff(code, axis=1) != 0).sum(axis=1)
    return J + 1, J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--edges", default="bin_edges.json")
    ap.add_argument("--win", type=int, default=60)
    ap.add_argument("--out", default="c17_k_strata.json")
    ap.add_argument("--ks", default="1,2,3,4", help="分层：1,2,3,4 表示 k=4 及以上合并为 4+")
    args = ap.parse_args()

    import h5py

    edges_meta = json.load(open(args.edges, encoding="utf-8"))
    e = edges_meta["edges"]
    bin_edges = [np.array(e["alt"], dtype=float), np.array(e["Mach"], dtype=float)]
    print(f"分箱边界(train 口径): alt={bin_edges[0].tolist()}  Mach={bin_edges[1].tolist()}")

    with h5py.File(args.h5, "r") as f:
        W_all = np.vstack([f["W_dev"][:], f["W_test"][:]])
        unit = np.vstack([f["A_dev"][:], f["A_test"][:]])[:, 0].astype(int)

    ks = [int(x) for x in args.ks.split(",")]
    kmax = max(ks)

    rows = []          # 逐 (arm, seed, k) 明细
    per_arm = {}       # arm -> k -> 累积列表

    # 只取 fixed99 口径，且排除 _ck（checkpoint 变体）等非正式分数
    files = [p for p in sorted(glob.glob(os.path.join(args.npz_dir, "raw_scores_*_fixed99.npz")))
             if "_ck" not in os.path.basename(p)]
    print(f"找到 {len(files)} 个 fixed99 分数文件\n")
    for path in files:
        base = os.path.basename(path)
        arm = base.split("_seed")[0].replace("raw_scores_", "")
        seed = base.split("_seed")[1].replace(".npz", "")
        d = np.load(path, allow_pickle=True)
        units = sorted(int(k_.split("_")[1]) for k_ in d.files if k_.startswith("scores_"))

        for u in units:
            sc = d[f"scores_{u}"].astype(float)
            lb = d[f"labels_{u}"].astype(int)
            n_win = len(sc)
            kk, J = window_k(W_all[unit == u], n_win, bin_edges, win=args.win)
            assert len(kk) == n_win, (u, len(kk), n_win)

            # θ：机组内纯窗负样本 P99（与 F2a 一致）
            pure_neg = (kk == 1) & (lb == 0)
            if pure_neg.sum() < 50:
                continue
            theta = float(np.percentile(sc[pure_neg], 99))

            for k in ks:
                m = (kk == k) if k < kmax else (kk >= kmax)
                n = int(m.sum())
                if n < 30:
                    continue
                neg = m & (lb == 0)
                pos = m & (lb == 1)
                rows.append(dict(
                    arm=arm, seed=seed, unit=int(u), k=int(k), n=n,
                    n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                    abn_rate=float(lb[m].mean()),
                    auc=rank_auc(sc[m], lb[m]),
                    det=float((sc[pos] > theta).mean()) if pos.sum() else float("nan"),
                    fpr=float((sc[neg] > theta).mean()) if neg.sum() else float("nan"),
                    theta=theta,
                ))
                per_arm.setdefault(arm, {}).setdefault(k, []).append(rows[-1])

    # ── 汇总：先按 (arm, seed) 对机组做样本量加权平均，再跨种子取均值 ──
    summary = {}
    for arm, byk in per_arm.items():
        seeds = sorted({r["seed"] for k in byk for r in byk[k]})
        summary[arm] = {}
        for k, rs in byk.items():
            seed_vals = {}
            for sd in seeds:
                sub = [r for r in rs if r["seed"] == sd]
                if not sub:
                    continue
                n_tot = sum(r["n"] for r in sub)
                seed_vals[sd] = {
                    "auc": float(np.average([r["auc"] for r in sub],
                                            weights=[r["n"] for r in sub])),
                    "det": float(np.nansum([r["det"] * r["n_pos"] for r in sub]) /
                                 max(1, np.sum([r["n_pos"] for r in sub]))),
                    "fpr": float(np.nansum([r["fpr"] * r["n_neg"] for r in sub]) /
                                 max(1, np.sum([r["n_neg"] for r in sub]))),
                    "n": int(n_tot),
                    "abn_rate": float(np.average([r["abn_rate"] for r in sub],
                                                 weights=[r["n"] for r in sub])),
                }
            if not seed_vals:
                continue
            summary[arm][str(k)] = {
                "n_seeds": len(seed_vals),
                "n_win_mean": float(np.mean([v["n"] for v in seed_vals.values()])),
                "auc_mean": float(np.mean([v["auc"] for v in seed_vals.values()])),
                "auc_sd": float(np.std([v["auc"] for v in seed_vals.values()], ddof=0)),
                "det_mean": float(np.mean([v["det"] for v in seed_vals.values()])),
                "fpr_mean": float(np.mean([v["fpr"] for v in seed_vals.values()])),
                "abn_rate_mean": float(np.mean([v["abn_rate"] for v in seed_vals.values()])),
            }

    # ── 打印 ──
    print(f"{'arm':<14}{'k':>4}{'窗数':>9}{'异常率':>9}{'AUC':>9}{'ΔAUC':>9}{'det@θ':>9}{'FPR@θ':>9}")
    print("-" * 76)
    for arm in sorted(summary):
        base_auc = summary[arm].get("1", {}).get("auc_mean", float("nan"))
        for k in sorted(summary[arm], key=int):
            v = summary[arm][k]
            print(f"{arm:<14}{k:>4}{v['n_win_mean']:>9.0f}{v['abn_rate_mean']:>9.3f}"
                  f"{v['auc_mean']:>9.4f}{v['auc_mean'] - base_auc:>+9.4f}"
                  f"{v['det_mean']:>9.3f}{v['fpr_mean']:>9.3f}")
        print()

    out = dict(
        strata_def="k = J_w + 1 = 窗内 alt/Mach 3x3 格数；k>=kmax 合并",
        theta_def="within-unit P99 of pure-window (k=1) negatives (transductive, descriptive)",
        bin_edges=edges_meta,
        ks=ks, win=args.win,
        summary=summary, rows=rows,
    )
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)

    # ── 判读：AUC 随 k 是否单调下降 ──
    print("=" * 76)
    for arm in sorted(summary):
        ks_sorted = sorted(summary[arm], key=int)
        if len(ks_sorted) < 2:
            continue
        a = [summary[arm][k]["auc_mean"] for k in ks_sorted]
        trend = "单调下降" if all(a[i] >= a[i + 1] for i in range(len(a) - 1)) else \
                ("单调上升" if all(a[i] <= a[i + 1] for i in range(len(a) - 1)) else "非单调")
        drop = a[0] - a[-1]
        print(f"  {arm:<14} k={ks_sorted[0]}→{ks_sorted[-1]}: AUC {a[0]:.4f}→{a[-1]:.4f} "
              f"(Δ={drop:+.4f}, {trend})")
    print(f"\nDONE -> {args.out}")


if __name__ == "__main__":
    main()
