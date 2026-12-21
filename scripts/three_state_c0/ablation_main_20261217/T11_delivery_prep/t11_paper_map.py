# -*- coding: utf-8 -*-
"""t11 交付准备：论文表图对应表（只读核对，供 Codex；绝不写回 TeX）。
以当前 yanputhesis-sample.tex 为基础，将本批完成组（G1-G4核定口径/P1-A/P1-B/P1-C相关）的
表/图/正文数字映射到权威结果文件，并逐项复算核对。输出 paper_table_figure_map.md。
TeX 数值为只读转录（带行号）；源值由统计文件/CSV 复算。容差：4位小数±5e-5，2位百分数±0.005pp。
"""
import json, os, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(ROOT, ".."))
REVIEW = os.path.abspath(os.path.join(RES, "..", "04_实验结果汇总", "DS02_标签与基线复核_20261218"))
TEX = os.path.abspath(os.path.join(RES, "..", "..", "2-论文过程", "Yet-Another-LaTeX-Template-for-NPU-Thesis", "yanputhesis-sample.tex"))
SEEDS = [42, 123, 456, 789, 2024]

def jload(p):
    with open(p, encoding="utf-8-sig") as f: return json.load(f)
def csvload(p):
    with open(p, encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

C = jload(os.path.join(HERE, "corrected", "corrected_arms.json"))
CP = jload(os.path.join(HERE, "corrected", "corrected_paired.json"))
P1A = jload(os.path.join(HERE, "p1a", "p1a_recomputed.json"))
P1B = jload(os.path.join(HERE, "p1b", "p1b_recomputed.json"))
PS = csvload(os.path.join(HERE, "corrected", "corrected_per_seed.csv"))
AM = csvload(os.path.join(REVIEW, "all_metrics.csv"))
EV = csvload(os.path.join(REVIEW, "events.csv"))
ROC = csvload(os.path.join(REVIEW, "roc.csv"))

ROWS = []   # (条目, TeX行号, TeX值, 源值, 源文件, 状态)
def chk(item, line, tex, src, srcfile, tol=5e-5):
    if src is None:
        ROWS.append((item, line, tex, "—", srcfile, "仅指针(待Codex核对)")); return
    ok = abs(float(tex)-float(src)) <= tol
    ROWS.append((item, line, tex, f"{float(src):.6g}", srcfile, "一致" if ok else "**不一致**"))

def arm_mean(arm, k):
    if k == "early":  # corrected_arms 未单列 early；由逐种子行复算
        return float(np.mean([float(r["early"]) for r in PS if r["arm"] == arm and r["unit"] == "all"]))
    return C["arms"][arm]["metrics"][k]["mean"]
def arm_std(arm, k): return C["arms"][arm]["metrics"][k]["std_ddof1"]
def test(fam, a, b):
    return next(t for t in CP["tests"] if t["family"] == fam and t["A"] == a and t["B"] == b)

# ---- tab:main-ablation（L1817-1840）：综合得分 mean±std / n / Δ(full−对照) / p_Holm
tex_main = {"full": (0.9231, 0.0093, None, None, None),
            "no": (0.8781, 0.0062, 4, 0.0463, 0.0168),
            "scale": (0.9109, 0.0118, 5, 0.0123, 0.2158),
            "shift": (0.9172, 0.0073, 4, 0.0047, 0.3424),
            "det": (0.9063, 0.0155, 5, 0.0168, 0.1608),
            "sampnokl": (0.9225, 0.0207, 5, 0.0007, 0.9148),
            "concat": (0.9114, 0.0114, 5, 0.0117, 0.2473),
            "resid": (0.9190, 0.0053, 5, 0.0042, 0.4859)}
fam_of = {"no": ("F1aux", "full", "no"), "scale": ("F1", "full", "scale"), "shift": ("F1", "full", "shift"),
          "det": ("F2", "full", "det"), "sampnokl": ("F2", "full", "sampnokl"),
          "concat": ("F4", "full", "concat"), "resid": ("F4", "full", "resid")}
for arm, (m, s, n, d, p) in tex_main.items():
    chk(f"tab:main-ablation {arm} 均值", "1826-1834", m, arm_mean(arm, "score"), "corrected/corrected_arms.json")
    chk(f"tab:main-ablation {arm} std", "1826-1834", s, arm_std(arm, "score"), "corrected/corrected_arms.json")
    if n is not None:
        fam, a, b = fam_of[arm]; t = test(fam, a, b)
        chk(f"tab:main-ablation {arm} 配对数", "1826-1834", n, t["n"], "corrected/corrected_paired.json", 0)
        chk(f"tab:main-ablation {arm} 配对差", "1826-1834", d, t["mean_diff"], "corrected/corrected_paired.json")
        chk(f"tab:main-ablation {arm} p_Holm", "1826-1834", p, t["p_holm"], "corrected/corrected_paired.json")
ROWS.append(("tab:main-ablation 表征层调制", "1833", "未收敛(n=0)", "repr 5/5发散 FAILED在案", "G4_mod_position/per_seed/*.FAILED.json", "一致(描述性)"))
# 正文 L1842 符号检验 0.125
chk("正文L1842 no vs full 符号p", "1842", 0.125, test("F1aux", "full", "no")["sign_test_p"], "corrected/corrected_paired.json")
# 正文 L1852 保守Holm(3)（不可检验按p=1）
p1 = test("F4", "full", "concat")["p_raw"]; p2 = test("F4", "full", "resid")["p_raw"]
cons1 = min(1, 3*p1); cons2 = min(1, max(3*p1, 2*p2))
chk("正文L1852 保守Holm concat", "1852", 0.3710, cons1, "corrected/corrected_paired.json(F4 p_raw推)")
chk("正文L1852 保守Holm resid", "1852", 0.9719, cons2, "corrected/corrected_paired.json(F4 p_raw推)")

# ---- 正文 L1848 G3 核定口径晚段AUC
chk("正文L1848 全局+ID 晚段AUC均值", "1848", 0.9836, arm_mean("full", "late"), "corrected/corrected_arms.json")
chk("正文L1848 全局+ID 晚段AUC std", "1848", 0.0036, arm_std("full", "late"), "corrected/corrected_arms.json")
chk("正文L1848 逐窗+ID 晚段AUC均值", "1848", 0.5176, arm_mean("perwin", "late"), "corrected/corrected_arms.json")
chk("正文L1848 逐窗+ID 晚段AUC std", "1848", 0.0016, arm_std("perwin", "late"), "corrected/corrected_arms.json")

# ---- 正文 L1850 P1-B
t5 = next(t for t in P1B["tests"] if t["metric"] == "composite5")
tl = next(t for t in P1B["tests"] if t["metric"] == "auc_late")
chk("正文L1850 IN composite5", "1850", 0.7831, t5["IN_mean"], "p1b/p1b_recomputed.json")
chk("正文L1850 ID composite5", "1850", 0.9176, t5["ID_mean"], "p1b/p1b_recomputed.json")
chk("正文L1850 IN 晚段AUC", "1850", 0.8846, tl["IN_mean"], "p1b/p1b_recomputed.json")
chk("正文L1850 ID 晚段AUC", "1850", 0.9805, tl["ID_mean"], "p1b/p1b_recomputed.json")
chk("正文L1850 符号p", "1850", 0.0625, t5["sign_test_p"], "p1b/p1b_recomputed.json")
# 健康窗误报率 = confusion FPR 均值（全部健康测试窗）
def conf_fpr_mean(group, arm):
    B = os.path.join(ROOT, group, "per_seed")
    vals = []
    for s in SEEDS:
        tag = f"p1a_{arm}_s{s}" if group == "P1A_strict" else f"p1b_in_s{s}"
        p = os.path.join(B, tag+".json")
        if os.path.exists(p):
            c = jload(p)["p1a_eval"]["confusion"]; vals.append(c["FP"]/(c["FP"]+c["TN"]))
    return float(np.mean(vals))
chk("正文L1850 IN 健康窗FPR%", "1850", 6.26, conf_fpr_mean("P1B_entry", "in")*100, "P1B per_seed p1a_eval.confusion", 0.005)
chk("正文L1850 ID 健康窗FPR%", "1850", 7.54, conf_fpr_mean("P1A_strict", "full")*100, "P1A per_seed p1a_eval.confusion", 0.005)

# ---- tab:ds02traditional（L1719-1735）
trad_tex = {"中位数偏差": ("history-MAD", 0.4873, 0.4841, 0.4993, 0.0437, 0.0424, 0.5837),
            "主成分重构": ("history-PCA", 0.6387, 0.4973, 0.7795, 0.1449, 0.0658, 0.7134),
            "工况线性回归": ("history-OLS", 0.6700, 0.5156, 0.8270, 0.0284, 0.0092, 0.7094),
            "近邻距离": ("history-KNN", 0.5582, 0.4851, 0.6405, 0.1569, 0.1453, 0.6341),
            "局部离群因子": ("history-LOF", 0.5439, 0.4941, 0.5993, 0.0589, 0.0742, 0.5940)}
for name, (arm, af, ae, al, rec, fpr, sc) in trad_tex.items():
    r = next(x for x in AM if x["arm"] == arm and x["unit"] == "all")
    for lbl, tv, k in [("全段AUC", af, "full"), ("早段AUC", ae, "early"), ("晚段AUC", al, "late"),
                       ("召回", rec, "recall"), ("误报", fpr, "fpr"), ("综合", sc, "score")]:
        chk(f"tab:ds02traditional {name} {lbl}", "1727-1731", tv, float(r[k]), "DS02复核包/all_metrics.csv(unit=all)")
for lbl, tv, k in [("全段AUC", 0.8983, "full"), ("早段AUC", 0.8115, "early"), ("晚段AUC", 0.9836, "late"),
                   ("召回", 0.7686, "recall"), ("误报", 0.0995, "fpr"), ("综合", 0.9231, "score")]:
    chk(f"tab:ds02traditional Chronos-FRD {lbl}", "1732", tv, arm_mean("full", k), "corrected/corrected_arms.json")
r_ols = next(x for x in AM if x["arm"] == "history-OLS" and x["unit"] == "all")
chk("正文L1737 OLS检出窗数TP", "1737", 660, int(r_ols["TP"]), "DS02复核包/all_metrics.csv", 0)
chk("正文L1737 OLS误报窗数FP", "1737", 96, int(r_ols["FP"]), "DS02复核包/all_metrics.csv", 0)

# ---- tab:healthy-scale-paired（L1743-1756）+ 正文L1758
tex_hp = {"full": (5, 0.9176, 0.0207, 0.8966, 0.8111, 7.54),
          "no": (4, 0.8798, 0.0046, 0.8508, 0.7394, 7.39),
          "cnnae": (5, 0.8954, 0.0189, 0.8512, 0.7238, 10.81)}
def p1a_metric_mean(arm, key):
    B = os.path.join(ROOT, "P1A_strict", "per_seed")
    vals = []
    for s in SEEDS:
        p = os.path.join(B, f"p1a_{arm}_s{s}.json")
        if os.path.exists(p): vals.append(jload(p)["p1a_eval"][key])
    return float(np.mean(vals))
for arm, (n, m, sd, af, ae, hf) in tex_hp.items():
    a = P1A["arms"][arm]
    chk(f"tab:healthy-scale-paired {arm} n", "1751-1753", n, a["n"], "p1a/p1a_recomputed.json", 0)
    chk(f"tab:healthy-scale-paired {arm} 均值", "1751-1753", m, a["composite5_mean"], "p1a/p1a_recomputed.json")
    chk(f"tab:healthy-scale-paired {arm} std", "1751-1753", sd, a["composite5_std_ddof1"], "p1a/p1a_recomputed.json")
    chk(f"tab:healthy-scale-paired {arm} 全段AUC", "1751-1753", af, p1a_metric_mean(arm, "auc_full"), "P1A per_seed p1a_eval")
    chk(f"tab:healthy-scale-paired {arm} 早段AUC", "1751-1753", ae, p1a_metric_mean(arm, "auc_early"), "P1A per_seed p1a_eval")
    chk(f"tab:healthy-scale-paired {arm} 健康FPR%", "1751-1753", hf, conf_fpr_mean("P1A_strict", arm)*100, "P1A per_seed p1a_eval.confusion", 0.005)
tf = next(t for t in P1A["tests"] if t["B"] == "no"); tc = next(t for t in P1A["tests"] if t["B"] == "cnnae")
chk("正文L1758 full-no Δ", "1758", 0.0342, tf["mean_diff"], "p1a/p1a_recomputed.json")
chk("正文L1758 full-cnnae Δ", "1758", 0.0222, tc["mean_diff"], "p1a/p1a_recomputed.json")
chk("正文L1758 full-no p_Holm", "1758", 0.0841, tf["p_holm"], "p1a/p1a_recomputed.json")
chk("正文L1758 full-cnnae p_Holm", "1758", 0.3750, tc["p_holm"], "p1a/p1a_recomputed.json")
ROWS.append(("正文L1758 full-cnnae p_Holm 说明", "1758", "TeX=0.3750",
             f"复算Holm={tc['p_holm']:.4f}；0.3750=符号检验p({tc['sign_test_p']:.4f})",
             "p1a/p1a_recomputed.json", "**待Codex澄清**：正文称Holm校正p，但数值等于符号检验p；P1A-F预注册Holm2=0.0841/0.1944"))
chk("正文L1760 PCA(strict) composite5", "1760", 0.8579, P1A["traditional_descriptive"]["pca"]["composite5"], "p1a/p1a_recomputed.json")

# ---- tab:detection-latency（L2257-2270）：复核包 events full s42 global k=1/3/5 first
tex_dl = {1: [-58.37, -20.05, -40.57, -53.55], 3: [-57.52, -18.95, -36.88, -49.43], 5: [-41.63, -18.40, -36.85, -47.93]}
for k, vals in tex_dl.items():
    for u, tv in zip(["11", "14", "15", "20"], vals):
        r = next(x for x in EV if x["arm"] == "full" and x["mode"] == "global" and x["k"] == str(k) and x["unit"] == u and x["seed"] == "42")
        chk(f"tab:detection-latency k={k} u{u}", "2265-2267", tv, float(r["first"]), "DS02复核包/events.csv(global,s42)", 0.005)

# ---- tab:selfcal-latency（L2289-2303）：5pct k3 s42
tex_sc = {"11": (1.27, 6.38, 6.38), "14": (0.56, None, None), "15": (2.00, 8.40, 8.40), "20": (3.87, -21.67, 11.68)}
for u, (fpr, first, post) in tex_sc.items():
    r = next(x for x in EV if x["arm"] == "full" and x["mode"] == "5pct" and x["k"] == "3" and x["unit"] == u and x["seed"] == "42")
    chk(f"tab:selfcal-latency u{u} 健康越限率%", "2297-2300", fpr, float(r["fpr"])*100, "DS02复核包/events.csv(5pct,k3,s42)", 0.005)
    if first is not None:
        chk(f"tab:selfcal-latency u{u} 首次告警", "2297-2300", first, float(r["first"]), "DS02复核包/events.csv(5pct,k3,s42)", 0.005)
        chk(f"tab:selfcal-latency u{u} 退化后延迟", "2297-2300", post, float(r["post"]), "DS02复核包/events.csv(5pct,k3,s42)", 0.005)
ROWS.append(("tab:selfcal-latency 标定阈值列", "2297-2300", "0.02168/0.79205/0.01201/0.00476", "events.csv无阈值列",
             "DS02复核包/supplement.py或diagnostics.py（生成脚本）", "仅指针(待Codex核对)"))

# ---- tab:ds02event（L2340-2356）：common k3（全局）+ fixed k3（机组）5种子
tex_ev = {"11": (3254, 45.73, 0.0, "5/5", 87.32), "14": (903, 124.92, 0.0, "0/5", None),
          "15": (2157, 42.28, 0.0, "5/5", 8.40), "20": (2921, 38.62, 1.64, "5/5", 11.68)}
for u, (nh, gr, ur, det, med) in tex_ev.items():
    rc = [x for x in EV if x["arm"] == "full" and x["mode"] == "common" and x["k"] == "3" and x["unit"] == u]
    rf = [x for x in EV if x["arm"] == "full" and x["mode"] == "fixed" and x["k"] == "3" and x["unit"] == u]
    chk(f"tab:ds02event u{u} 健康窗数", "2348-2351", nh, int(rc[0]["healthy"]), "DS02复核包/events.csv(common,k3)", 0)
    chk(f"tab:ds02event u{u} 全局事件率", "2348-2351", gr, float(np.mean([float(x["rate"]) for x in rc])), "DS02复核包/events.csv(common,k3,5seeds)", 0.005)
    chk(f"tab:ds02event u{u} 机组事件率", "2348-2351", ur, float(np.mean([float(x["rate"]) for x in rf])), "DS02复核包/events.csv(fixed,k3,5seeds)", 0.005)
    ndet = sum(1 for x in rf if x["positive"] == "1")
    ROWS.append((f"tab:ds02event u{u} 机组检出", "2348-2351", det, f"{ndet}/5", "DS02复核包/events.csv(fixed,k3)", "一致" if det == f"{ndet}/5" else "**不一致**"))
    if med is not None:
        posts = [float(x["post"]) for x in rf if x["positive"] == "1" and x["post"]]
        chk(f"tab:ds02event u{u} 延迟中位数", "2348-2351", med, float(np.median(posts)), "DS02复核包/events.csv(fixed,k3,post)", 0.005)

# ---- tab:app-dual（L2998-3017）：逐种子双口径
tex_dual = {42: (0.9280, 0.9130, 0.9868), 123: (0.9097, 0.8884, 0.9785), 456: (0.9181, 0.8997, 0.9813),
            789: (0.9332, 0.9174, 0.9853), 2024: (0.9266, 0.9119, 0.9862)}
full_rows = {int(r["seed"]): r for r in PS if r["arm"] == "full" and r["unit"] == "all"}
for s, (late, fullv, al) in tex_dual.items():
    r = full_rows[s]
    chk(f"tab:app-dual s{s} late综合", "3006-3010", late, float(r["score"]), "corrected/corrected_per_seed.csv")
    comp_full = (float(r["ap"])+float(r["full"])+float(r["f1"])+float(r["precision"])+1-float(r["fpr"]))/5
    chk(f"tab:app-dual s{s} full综合", "3006-3010", fullv, comp_full, "corrected/corrected_per_seed.csv(复算)")
    chk(f"tab:app-dual s{s} AUC_late", "3006-3010", al, float(r["late"]), "corrected/corrected_per_seed.csv")
chk("tab:app-dual 均值late", "3012", 0.9231, arm_mean("full", "score"), "corrected/corrected_arms.json")
chk("tab:app-dual 均值full", "3012", 0.9061, float(np.mean([(float(r["ap"])+float(r["full"])+float(r["f1"])+float(r["precision"])+1-float(r["fpr"]))/5 for r in full_rows.values()])), "corrected/corrected_per_seed.csv(复算)")
chk("tab:app-dual 均值AUC_late", "3012", 0.9836, arm_mean("full", "late"), "corrected/corrected_arms.json")

# ---- 正文L1776 低误报检出（roc.csv，4共同种子均值）
common_seeds = {"42", "123", "789", "2024"}
def roc_mean(stage, arm, col):
    vals = [float(r[col]) for r in ROC if r["stage"] == stage and r["arm"] == arm and r["key"].split("_")[1] in common_seeds]
    return float(np.mean(vals)) if vals else None
stages = sorted(set(r["stage"] for r in ROC))
s_full = next(s for s in stages if "全段" in s); s_early = next(s for s in stages if "早段" in s)
chk("正文L1776 full 全段det@1%FPR", "1776", 23.84, roc_mean(s_full, "full", "1pct")*100, "DS02复核包/roc.csv(4共同种子)", 0.005)
chk("正文L1776 full 早段det@1%FPR", "1776", 0.94, roc_mean(s_early, "full", "1pct")*100, "DS02复核包/roc.csv(4共同种子)", 0.005)
chk("正文L1776 full 早段det@5%FPR", "1776", 33.79, roc_mean(s_early, "full", "5pct")*100, "DS02复核包/roc.csv(4共同种子)", 0.005)
chk("正文L1776 no 早段det@5%FPR", "1776", 4.46, roc_mean(s_early, "no", "5pct")*100, "DS02复核包/roc.csv(4共同种子)", 0.005)
chk("正文L1776 full 早段det@10%FPR", "1776", 59.97, roc_mean(s_early, "full", "10pct")*100, "DS02复核包/roc.csv(4共同种子)", 0.005)
chk("正文L1776 no 早段det@10%FPR", "1776", 21.76, roc_mean(s_early, "no", "10pct")*100, "DS02复核包/roc.csv(4共同种子)", 0.005)

# ---- 仅指针条目（图/未入TeX结果）
ROWS += [
    ("fig:lowfpr", "1767-1772", "figures/audit-roc.pdf", "roc.csv + scores.npz", "DS02复核包/roc.csv；图由Codex生成", "仅指针(数据已核对)"),
    ("fig:sensor-onset", "2278-2283", "figures/fig-sensor-onset.pdf", "u20逐通道误差（复核包diagnostics.py）", "DS02复核包/diagnostics.py", "仅指针(待Codex核对)"),
    ("fig:n01-evidence", "2307-2312", "figures/review-alarm.pdf", "events.csv(5pct/global,k3,s42)+scores.npz", "DS02复核包/events.csv", "仅指针(数据已核对)"),
    ("fig:detection-timeline", "2318-2323", "figures/review-stages.pdf", "scores.npz+windows.csv(阶段越限率)", "DS02复核包/scores.npz", "仅指针(待Codex核对)"),
    ("G1支路贡献图(t10)", "未入TeX", "—", "g1_branch_contribution.png/.pdf", "G1_film_branch/figures/（原标签历史口径）", "仅指针：核定口径图如需由Codex定夺；原标签图不得与核定表混排"),
    ("P1-C事件级/预算结果", "未入TeX", "—", "p1c_recomputed.json + machine_readable/", "P1C_事件级评价与在线稳定性_20261219/", "仅指针：k3确认/预算≤1次100h，全局P99下无臂达标（full 39.1/no 31.4/cnnae 67.9），供Codex写入"),
    ("tab:film-gain/fig:film-gain(DS04/07)", "1920-1961", "核定标签增益", "P0C核查包", "P0C_外部数据与历史消融核查_20261218/", "仅指针：不在本批清单（t14域）"),
]

# ---- 输出
n_ok = sum(1 for r in ROWS if r[5] == "一致")
n_bad = sum(1 for r in ROWS if "不一致" in r[5])
n_flag = sum(1 for r in ROWS if "待Codex" in r[5])
L = ["# 论文表图对应表（t11 交付准备，只读核对供 Codex）", "",
     f"> 基准 TeX：`2-论文过程/Yet-Another-LaTeX-Template-for-NPU-Thesis/yanputhesis-sample.tex`（只读，未写回）。",
     f"> 权威口径：P0-A 核定标签（v2）重评分（DS02_标签与基线复核_20261218/windows.csv + audit.py 方法，本目录独立复算 diff=0）。",
     f"> 核对 {len(ROWS)} 项：一致 {n_ok}；不一致 {n_bad}；待Codex澄清/指针 {n_flag}。",
     "> 原标签历史结果（t10，0.9221 等）不得与核定口径（0.9231 等）混排（P0A 报告§5）。", "",
     "| 条目 | TeX行号 | TeX值(只读转录) | 复算源值 | 源文件 | 状态 |",
     "|---|---|---|---|---|---|"]
for item, line, tv, sv, sf, st in ROWS:
    L.append(f"| {item} | {line} | {tv} | {sv} | {sf} | {st} |")
L += ["", "## 需 Codex 处理的事项", "",
      "1. **正文L1758**：full-cnnae 的\u201cHolm校正p=0.3750\u201d与预注册 P1A-F Holm2 复算值 0.1944 不符；0.3750 恰为符号检验 p。请澄清口径（改数值或改表述）。",
      "2. tab:selfcal-latency 标定阈值列、fig:sensor-onset、fig:detection-timeline 的生成脚本输出请 Codex 自行复核（本表仅指针）。",
      "3. P1-C 事件级/误报预算结果与 G1 支路贡献图尚未入 TeX；是否写入及口径（核定标签）由 Codex 决定，机器可读件已备。",
      "4. 本批未含 G5/G6/T16 及 T17-T22（未完成或不在清单）；T16 完成后需补核定口径统计再入表。", "",
      "## 源文件索引", "",
      "- 核定重算：`T11_delivery_prep/corrected/`（corrected_arms.json / corrected_paired.json / corrected_per_seed.csv）",
      "- P1-A/B/C：`T11_delivery_prep/p1a|p1b|p1c/`；机器可读：`T11_delivery_prep/machine_readable/`",
      "- 复核包：`04_实验结果汇总/DS02_标签与基线复核_20261218/`（windows.csv/rescored.csv/paired.csv/all_metrics.csv/events.csv/roc.csv）",
      "- 原标签历史：`T10_stats_recompute/` 与 `T11_delivery_prep/original_label/`"]
open(os.path.join(HERE, "paper_table_figure_map.md"), "w", encoding="utf-8", newline="").write("\n".join(L))
print(f"map: {len(ROWS)}项, 一致{n_ok}, 不一致{n_bad}, 待澄清/指针{n_flag}")
for r in ROWS:
    if "不一致" in r[5]:
        print("MISMATCH:", r[0], "TeX=", r[2], "src=", r[3])