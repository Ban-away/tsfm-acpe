# -*- coding: utf-8 -*-
"""
F1-Jdose：FD004 混合度剂量反应（缺口 a，零训练）。

问题：FD00x 纯窗 0/680，纯度分层不可用；但每窗工况切换数 J_w（F1 已冻结
口径：cond_key_round=(0,2,0)、W=STR=30、测试机组 162–249）与异常检测性能
之间是否存在剂量反应——混合度越高的窗，检出率是否越低、FPR 是否越高。

分数来源：fd004_attr_v2_s{42,123,456,789}.npz（归因实验落盘的逐窗分数，
scores/labels/engines 各 680 维；注意其 ops 字段不可用于定位窗口，故 J
由 train_FD004.txt 按冻结口径重算，经"逐机组窗数断言"对齐）。

阈值：机组内负样本窗分数 P95（FD00x 主协议），另报 P99 对照。
限定：transductive 阈值（机组内、同一批样本上计算），FPR 被压在约 5%，
层间 FPR 差异是相对比较，非部署期误报率。

用法（在服务器 /root/autodl-tmp 下）：
  python f1_jdose_fd004.py --txt data/C-MAPSS/train_FD004.txt \
      --npz_dir logs_results --out logs_results/f1_jdose_fd004.json
"""
import argparse
import glob
import json
import os

import numpy as np

COND_KEY_ROUND = (0, 2, 0)
W = 30
STR = 30
TEST_UNITS = (162, 250)


def load_txt(path):
    with open(path, encoding="utf-8") as f:
        rows = [l.split() for l in f.read().strip().split("\n") if l.strip()]
    return np.array(rows, dtype=float)


def cond_codes(S):
    r1, r2, r3 = COND_KEY_ROUND
    key = np.stack([np.round(S[:, 0], r1), np.round(S[:, 1], r2),
                    np.round(S[:, 2], r3)], axis=1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.astype(int)


def unit_window_J(codes_u):
    """单机组工况码序列 → 每窗 J（窗 [30j, 30j+30)，不重叠）"""
    n_win = len(codes_u) // STR
    w = codes_u[: n_win * STR].reshape(n_win, STR)
    return (np.diff(w, axis=1) != 0).sum(axis=1), n_win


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


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", required=True)
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--npz_glob", default="fd004_attr_v2_s*.npz")
    ap.add_argument("--qtl", type=float, nargs=2, default=[33.3, 66.7],
                    help="J 分层切点（全局分位，%%）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = load_txt(args.txt)
    unit_col = data[:, 0].astype(int)
    codes_all = cond_codes(data[:, 2:5])

    # 逐测试机组重算窗级 J
    J_by_unit = {}
    for u in range(*TEST_UNITS):
        m = unit_col == u
        if m.sum() == 0:
            continue
        J, n_win = unit_window_J(codes_all[m])
        J_by_unit[u] = J

    j_all = np.concatenate([J_by_unit[u] for u in sorted(J_by_unit)])
    q1, q2 = np.percentile(j_all, args.qtl)
    layer_def = dict(cutpoints=[float(q1), float(q2)],
                     note="L: J<=q1; M: q1<J<=q2; H: J>q2（全局分位）")

    def layer_of(J):
        return np.where(J <= q1, 0, np.where(J <= q2, 1, 2))

    results = {}
    for path in sorted(glob.glob(os.path.join(args.npz_dir, args.npz_glob))):
        name = os.path.basename(path)
        d = np.load(path, allow_pickle=True)
        sc_all = d["scores"].astype(float)
        lb_all = d["labels"].astype(int)
        eng_all = d["engines"].astype(int)
        assert len(sc_all) == len(j_all), (name, len(sc_all), len(j_all))

        # 窗序对齐：npz 按 engines 顺序给出各窗 → 逐机组检查窗数一致后拼接 J
        J_aligned = np.empty_like(j_all)
        pos = 0
        for u in sorted(J_by_unit):
            n_u = int((eng_all == u).sum())
            assert n_u == len(J_by_unit[u]), (name, u, n_u, len(J_by_unit[u]))
            idx = np.where(eng_all == u)[0]
            assert (np.diff(idx) == 1).all(), (name, u, "engines 非连续块")
            J_aligned[idx] = J_by_unit[u]

        lay = layer_of(J_aligned)
        neg = lb_all == 0
        per_unit_theta = {}
        for u in np.unique(eng_all):
            mu = eng_all == u
            if neg[mu].sum() == 0:
                continue
            per_unit_theta[int(u)] = float(np.percentile(sc_all[mu & neg], 95))
        theta_by_win = np.array([per_unit_theta[int(u)] for u in eng_all])
        theta99_by_win = np.array([
            float(np.percentile(sc_all[(eng_all == int(u)) & neg], 99))
            for u in eng_all])

        run = dict(seed=os.path.basename(name).split("_s")[-1].replace(".npz", ""),
                   layers={}, spearman={})
        for li, lname in enumerate(["L", "M", "H"]):
            m = lay == li
            n_pos = int((m & ~neg).sum())
            n_neg_l = int((m & neg).sum())
            det = sc_all > theta_by_win
            det99 = sc_all > theta99_by_win
            entry = dict(
                n_win=int(m.sum()), n_pos=n_pos, n_neg=n_neg_l,
                J_median=float(np.median(J_aligned[m])),
                J_min=int(J_aligned[m].min()), J_max=int(J_aligned[m].max()),
                tpr_p95=float(det[m & ~neg].mean()) if n_pos else float("nan"),
                tpr_p99=float(det99[m & ~neg].mean()) if n_pos else float("nan"),
                fpr_p95=float(det[m & neg].mean()) if n_neg_l else float("nan"),
                fpr_p99=float(det99[m & neg].mean()) if n_neg_l else float("nan"),
                n_above_p95=int(det[m & neg].sum()),
                auc_layer=rank_auc(sc_all[m], lb_all[m]),
            )
            run["layers"][lname] = entry

        det = sc_all > theta_by_win
        run["spearman"]["det_vs_J"] = spearman(J_aligned, det.astype(float))
        run["spearman"]["score_vs_J_neg"] = spearman(
            J_aligned[neg], sc_all[neg])
        results[name] = run

    # 跨种子汇总
    layers_agg = {}
    for lname in ["L", "M", "H"]:
        agg = {}
        for key in ["tpr_p95", "tpr_p99", "fpr_p95", "fpr_p99", "auc_layer"]:
            vals = [r["layers"][lname][key] for r in results.values()
                    if not np.isnan(r["layers"][lname][key])]
            agg[key] = dict(
                mean=float(np.mean(vals)), sd_ddof0=float(np.std(vals, ddof=0)),
                per_seed=[float(x) for x in vals])
        layers_agg[lname] = agg
    sp_agg = {}
    for key in ["det_vs_J", "score_vs_J_neg"]:
        vals = [r["spearman"][key] for r in results.values()
                if not np.isnan(r["spearman"][key])]
        sp_agg[key] = dict(mean=float(np.mean(vals)),
                           sd_ddof0=float(np.std(vals, ddof=0)),
                           per_seed=[float(x) for x in vals])

    out = dict(
        script="f1_jdose_fd004.py",
        frozen_constants=dict(cond_key_round=COND_KEY_ROUND, W=W, STR=STR,
                              test_units="id 162-249"),
        threshold_def="within-unit P95 of negative windows (transductive); "
                      "P99 as control. FD00x 主协议口径",
        caveat="分数来自 fd004_attr_v2 归因实验（N_S=7 传感器子集）；J 按 F1 冻结口径"
               "由 train_FD004.txt 重算，经逐机组窗数断言对齐",
        layer_def=layer_def, layers_agg=layers_agg, spearman_agg=sp_agg,
        runs=results,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print(f"J 分层切点: q1={q1:.1f} q2={q2:.1f}  (J 全局范围 {j_all.min()}–{j_all.max()})")
    print(f"{'层':<4}{'n_win':>7}{'n_pos':>7}{'J中位':>7}"
          f"{'TPR@P95':>10}{'FPR@P95':>10}{'AUC':>8}")
    for lname in ["L", "M", "H"]:
        a = layers_agg[lname]
        n_win = sum(r["layers"][lname]["n_win"] for r in results.values()) / len(results)
        n_pos = sum(r["layers"][lname]["n_pos"] for r in results.values()) / len(results)
        jmed = sum(r["layers"][lname]["J_median"] for r in results.values()) / len(results)
        print(f"{lname:<4}{n_win:>7.0f}{n_pos:>7.0f}{jmed:>7.0f}"
              f"{a['tpr_p95']['mean'] * 100:>9.2f}%{a['fpr_p95']['mean'] * 100:>9.2f}%"
              f"{a['auc_layer']['mean']:>8.4f}")
    print(f"\nSpearman(检出, J) = {sp_agg['det_vs_J']['mean']:+.4f} ± "
          f"{sp_agg['det_vs_J']['sd_ddof0']:.4f}  (n={len(results)} 种子)")
    print(f"Spearman(负样本分数, J) = {sp_agg['score_vs_J_neg']['mean']:+.4f} ± "
          f"{sp_agg['score_vs_J_neg']['sd_ddof0']:.4f}")
    print(f"\n已写出 {args.out}")


if __name__ == "__main__":
    main()
