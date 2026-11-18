# -*- coding: utf-8 -*-
"""verify0_condnorm_transfer: 格内归一化对"微调主协议"的迁移性检验（纯本地 CPU，只读 JSON）。

目的：13:10 的 verify0_condnorm_probe/unsup 得到"格内归一化让冻结探针 AUC_eq 从 0.33 跳到 0.77"，
本脚本检验该预处理结论是否能迁移到微调主协议（f2c_*_cond.json vs f2c_*.json，同 dataset/seed/arm 配对）。

三个口径同时报，避免单一阈值口径误导：
  1) fixed P95 统一分（协议既定，a-priori 阈值）
  2) oracle 最优阈值分（threshold sweep 上取最大 score，仅作上界参考，不可用于论文主张）
  3) 阈值无关 AUC_eq（逐机组等权）+ pooled
另附逐机组 ΔAUC 分布（受益/受损机组计数）。
"""
import json, os, glob, statistics as st

BASE = r"D:/Personal/wxw/西北工业大学/学习/0-毕业论文/方案与实验/实验结果/F_混合工况专项"
OUT = os.path.join(BASE, "verify0_condnorm_transfer.json")


def load(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return json.load(f)


def best_thr(d):
    at = d.get("all_thresholds") or {}
    if not at:
        return None
    k = max(at, key=lambda x: at[x].get("score", -1))
    return {"thr": k, **at[k]}


def pooled(d):
    note = d["primary"].get("auc_note", "")
    try:
        return float(note.split("pooled=")[-1])
    except Exception:
        return None


def unit_delta(a, b):
    """per-unit AUC: b(cond) - a(base)，仅比较两侧都有的机组。"""
    pa, pb = a.get("per_unit_auc") or {}, b.get("per_unit_auc") or {}
    keys = sorted(set(pa) & set(pb), key=lambda x: int(x) if str(x).isdigit() else 0)
    ds = [pb[k] - pa[k] for k in keys]
    if not ds:
        return None
    up = sum(1 for x in ds if x > 0.05)
    dn = sum(1 for x in ds if x < -0.05)
    return {
        "n_units": len(ds),
        "mean_delta": round(st.mean(ds), 4),
        "median_delta": round(st.median(ds), 4),
        "n_up_gt005": up,
        "n_down_gt005": dn,
        "n_up": sum(1 for x in ds if x > 0),
        "n_down": sum(1 for x in ds if x < 0),
        "max_gain": round(max(ds), 4),
        "max_loss": round(min(ds), 4),
    }


def main():
    pairs = []
    for cond_path in sorted(glob.glob(os.path.join(BASE, "f2c_*_cond.json"))):
        cond_name = os.path.basename(cond_path)
        base_name = cond_name.replace("_cond.json", ".json")
        if not os.path.exists(os.path.join(BASE, base_name)):
            continue
        base, cond = load(base_name), load(cond_name)
        bp, cp = base["primary"], cond["primary"]
        bb, cb = best_thr(base), best_thr(cond)
        rec = {
            "arm": base.get("arm"),
            "dataset": base.get("dataset"),
            "seed": base.get("seed"),
            "score_P95": {"base": bp["score"], "cond": cp["score"],
                          "delta": round(cp["score"] - bp["score"], 4)},
            "score_oracle": ({"base": bb["score"], "cond": cb["score"],
                              "delta": round(cb["score"] - bb["score"], 4),
                              "thr_base": bb["thr"], "thr_cond": cb["thr"]}
                             if bb and cb else None),
            "auc_eq": {"base": bp["auc"], "cond": cp["auc"],
                       "delta": round(cp["auc"] - bp["auc"], 4)},
            "pooled": {"base": pooled(base), "cond": pooled(cond),
                       "delta": (round(pooled(cond) - pooled(base), 4)
                                 if pooled(base) is not None and pooled(cond) is not None else None)},
            "f1": {"base": bp["f1"], "cond": cp["f1"],
                   "delta": round(cp["f1"] - bp["f1"], 4)},
            "per_unit": unit_delta(base, cond),
        }
        pairs.append(rec)

    # 汇总：三口径的符号是否一致
    def sign(x):
        return 0 if x is None else (1 if x > 0.005 else (-1 if x < -0.005 else 0))

    summary = []
    for r in pairs:
        s_p95 = sign(r["score_P95"]["delta"])
        s_ora = sign(r["score_oracle"]["delta"]) if r["score_oracle"] else None
        s_auc = sign(r["auc_eq"]["delta"])
        summary.append({
            "arm": r["arm"], "dataset": r["dataset"], "seed": r["seed"],
            "d_score_P95": r["score_P95"]["delta"],
            "d_score_oracle": r["score_oracle"]["delta"] if r["score_oracle"] else None,
            "d_auc_eq": r["auc_eq"]["delta"],
            "consistent_all3": len({s_p95, s_ora, s_auc}) == 1,
            "signs": {"P95": s_p95, "oracle": s_ora, "auc": s_auc},
        })

    res = {
        "experiment": "格内(cond)归一化对微调主协议的迁移性：cond vs base 同 seed 配对",
        "note": "oracle 阈值分只作上界诊断，不可用于论文主张；论文口径仍为 fixed P95 + 逐机组等权 AUC",
        "n_pairs": len(pairs), "pairs": pairs, "summary": summary,
        "caveat": "每格 n=1 seed，仅作方向性判断；5 seed 复现前不得写入结论",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"{'arm':10s}{'ds':7s}{'sd':5s}{'dP95':>8s}{'dOracle':>9s}{'dAUC':>8s}{'dPooled':>9s}{'unit_mean':>10s}{'up/dn':>9s}")
    for r in pairs:
        u = r["per_unit"] or {}
        print(f"{r['arm']:10s}{r['dataset']:7s}{str(r['seed']):5s}"
              f"{r['score_P95']['delta']:>8.4f}"
              f"{(r['score_oracle']['delta'] if r['score_oracle'] else float('nan')):>9.4f}"
              f"{r['auc_eq']['delta']:>8.4f}"
              f"{(r['pooled']['delta'] if r['pooled']['delta'] is not None else float('nan')):>9.4f}"
              f"{u.get('mean_delta', float('nan')):>10.4f}"
              f"{str(u.get('n_up', '-')) + '/' + str(u.get('n_down', '-')):>9s}")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
