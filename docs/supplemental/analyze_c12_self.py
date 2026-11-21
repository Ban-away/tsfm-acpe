# -*- coding: utf-8 -*-
"""C12 self 补种到 n=5 后分析：self vs D臂等价性配对检验 + next/next_ps 汇总。
self/next/next_ps 读 results/json/C12_条件短路消融/c12_{mode}_s{seed}.json（metrics字段，v3 composite_5）。
D臂读 supplement_v146/e3/e3_D_film_seed*.json，按v3口径重算composite_5。
"""
import json, statistics as st, math
from pathlib import Path

R = Path(r"D:\Development\paper\code\results\json")
C12 = R / "C12_条件短路消融"
SEEDS = [42, 123, 456, 789, 2024]


def load_c12(mode):
    out = {}
    for s in SEEDS:
        p = C12 / f"c12_{mode}_s{s}.json"
        if p.exists():
            out[s] = json.loads(p.read_text(encoding="utf-8"))["metrics"]
    return out


def load_D():
    out = {}
    for s in SEEDS:
        m = json.loads((R / "supplement_v146" / "e3" / f"e3_D_film_seed{s}.json").read_text(encoding="utf-8"))["all_scores"]["max_P99"]
        m = dict(m)
        m["composite_5"] = (m["auc_late"] + m["auc_full"] + m["f1"] + m["acc"] + (1 - m["fpr"])) / 5
        out[s] = m
    return out


self_m = load_c12("self"); next_m = load_c12("next"); ps_m = load_c12("next_ps"); D_m = load_D()
print("self n=%d, next n=%d, next_ps n=%d, D n=%d" % (len(self_m), len(next_m), len(ps_m), len(D_m)))


def ms(d, k):
    v = [m[k] for m in d.values()]
    return st.mean(v), (st.pstdev(v) if len(v) > 1 else 0)


for name, d in [("self", self_m), ("next", next_m), ("next_ps", ps_m), ("D_arm", D_m)]:
    if d:
        c, cs = ms(d, "composite_5"); a, as_ = ms(d, "auc_late"); f, fs = ms(d, "fpr")
        print("%-8s comp5=%.4f±%.4f auc_late=%.4f±%.4f fpr=%.4f±%.4f (n=%d)" % (name, c, cs, a, as_, f, fs, len(d)))

# paired self vs D (common seeds)
common = sorted(set(self_m) & set(D_m))
if len(common) >= 2:
    dc = [D_m[s]["composite_5"] - self_m[s]["composite_5"] for s in common]
    da = [D_m[s]["auc_late"] - self_m[s]["auc_late"] for s in common]
    def pt(x):
        m = st.mean(x); sd = st.stdev(x); t = m / (sd / math.sqrt(len(x))) if sd > 0 else float("inf")
        return m, sd, t
    mc, sc, tc = pt(dc); ma, sa, ta = pt(da)
    print("配对 D-self: dcomp5=%.4f±%.4f t=%.3f | dAUC_late=%.4f±%.4f t=%.3f (n=%d)" % (mc, sc, tc, ma, sa, ta, len(common)))
    try:
        from scipy import stats as ss
        pc = ss.ttest_rel([D_m[s]["composite_5"] for s in common], [self_m[s]["composite_5"] for s in common]).pvalue
        pa = ss.ttest_rel([D_m[s]["auc_late"] for s in common], [self_m[s]["auc_late"] for s in common]).pvalue
        print("p(comp5)=%.5f p(AUC_late)=%.5f" % (pc, pa))
    except Exception as e:
        print("scipy不可用", e)
