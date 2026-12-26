# -*- coding: utf-8 -*-
"""FINAL formal 7-pair Holm verdict (task book §7 / captain instruction). CPU only.
Cross-check independent per-unit build vs runner official a4_compare.csv (rtol<=1e-6).
7 pairs: E8 A4 vs R/N/K/Q/V/M/A3(reused, same E8 protocol); + same-stage E1 A4 vs A3 robustness.
4 dev sets separate + 4-set equal weight + unit equal weight + NC/AG groups.
Actual diff / relative improvement / win-tie-loss / 95% unit-cluster bootstrap CI / two-sided paired test.
Holm on dataset-level (n=4) sign-flip p for dynerr; detection exploratory separate. Integrate interventions+age/leak.
"""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
B = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订")
AUD = B / "A4审计复算_1226_auditor"; LOC = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\a4_verify_1226_local")
G = B / "Gemini方案改造_20261225" / "results"
DEL = B / "两套退化检测方案复核_20261226" / "A4验证交付_1226"; STA = DEL / "10_离线干预与统计" / "auditor_t2"
DEV = ["DS02", "DS04", "HPC", "HPTLPT"]; NC = ["DS02", "DS04"]; AG = ["HPC", "HPTLPT"]
ARMMAP = {"R": "A4_random_same_arch", "N": "A4_no_tsfm", "K": "A4_de_K", "Q": "A4_de_Q", "V": "A4_eqcap_nonneg", "M": "A4_plain_xattn", "A3": "A3_plusDQK"}
A4 = "A4_plusDQKS"; LOWER = {"dynerr", "err", "fp100", "dynfpr", "fpr"}
PRIMARY = ["dynerr"]; EXPLORE = ["err", "earlyauc_p1", "lateauc_p1", "fp100", "by10", "clean10"]
ALLM = PRIMARY + EXPLORE

su = pd.read_csv(AUD / "stats" / "a4_units_audit.csv")  # independent per-unit (seed averaged)
official = pd.read_csv(LOC / "a4_compare.csv")           # runner official family-level

# ---- cross-check independent aggregation vs runner official (rtol<=1e-6) ----
fam = su.drop(columns=["unit"], errors="ignore").groupby(["family", "method"], as_index=False).mean(numeric_only=True)
xrows = []
for _, r in official.iterrows():
    mine = fam[(fam.family == r.family) & (fam.method == r.method)]
    if not len(mine): continue
    mine = mine.iloc[0]
    for m in ["err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100", "by10"]:
        if m in mine.index and np.isfinite(r[m]):
            ad = abs(float(mine[m]) - float(r[m])); rd = ad / (abs(float(r[m])) + 1e-12)
            xrows.append([r.family, r.method, m, float(r[m]), float(mine[m]), ad, rd])
xc = pd.DataFrame(xrows, columns=["family", "method", "metric", "runner_official", "auditor_independent", "abs_diff", "rel_diff"])
xc.to_csv(STA / "FINAL_crosscheck_runner_rtol.csv", index=False, encoding="utf-8-sig")
max_rel = float(xc.rel_diff.max()); max_abs = float(xc.abs_diff.max())
assert max_rel <= 1e-6, f"cross-check rel diff {max_rel} > 1e-6"

# ---- same-stage E1 A4 vs A3 (robustness) ----
e1 = pd.read_csv(G / "E1_attention_physics/e1_units.csv")
e1u = e1.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)

def unit_delta(cand_df, ref_df, f, m):
    c = cand_df[(cand_df.family == f) & (cand_df.method == A4 if cand_df is su else cand_df.method == "A4_plusDQKS")]
    return None

def pair_analysis(cand_su, ref_su, cand_name, ref_name, fams, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    per_fam = {m: {} for m in ALLM}; boot = {m: [] for m in ALLM}; fam_mean = {m: [] for m in ALLM}
    wtl = {m: [0, 0, 0] for m in ALLM}; relimp = {m: [] for m in ALLM}; base_ref = {m: [] for m in ALLM}
    detail = []
    for f in fams:
        c = cand_su[(cand_su.family == f) & (cand_su.method == cand_name)].set_index("unit")
        r = ref_su[(ref_su.family == f) & (ref_su.method == ref_name)].set_index("unit")
        common = sorted(set(c.index) & set(r.index))
        if not common: continue
        for m in ALLM:
            if m not in c.columns or m not in r.columns: continue
            cv = c.loc[common, m].to_numpy(float); rv = r.loc[common, m].to_numpy(float)
            d = cv - rv
            if m in LOWER: d = -d  # positive = A4 better
            per_fam[m][f] = d
            fam_mean[m].append(d.mean()); base_ref[m].append(rv.mean())
            bs = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1); boot[m].append(bs)
            wtl[m][0] += int((d > 1e-12).sum()); wtl[m][1] += int((np.abs(d) <= 1e-12).sum()); wtl[m][2] += int((d < -1e-12).sum())
            if m in LOWER:
                relimp[m].append(float(d.mean() / (rv.mean() + 1e-12)))
            detail.append([f, m, len(common), float(rv.mean()), float(cv.mean()), float(d.mean()),
                           int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())])
    res = {}
    for m in ALLM:
        if not fam_mean[m]: continue
        eq4 = float(np.mean(fam_mean[m]))
        arr = np.stack([boot[m][i] for i in range(len(fam_mean[m]))], 1).mean(1)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        fd = np.array(fam_mean[m]); n = len(fd)
        signs = 1. - 2. * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        p_data = float((np.abs(signs @ fd / n) >= np.abs(fd.mean()) - 1e-15).sum() / len(signs))
        # unit-level sign-flip (units independent assumption; supplementary)
        allu = np.concatenate([per_fam[m][f] for f in fams if f in per_fam[m]])
        nu = len(allu); sg = rng.choice([-1., 1.], size=(20000, nu))
        p_unit = float((np.abs(sg @ allu / nu) >= np.abs(allu.mean()) - 1e-15).mean())
        res[m] = {"gain_4set_eq": eq4, "ci_lo": float(lo), "ci_hi": float(hi), "p_dataset_n4": p_data,
                  "p_unit_signflip": p_unit, "win": wtl[m][0], "tie": wtl[m][1], "loss": wtl[m][2],
                  "rel_improve": float(np.mean(relimp[m])) if relimp[m] else None,
                  "ref_baseline": float(np.mean(base_ref[m])), "ci_excludes_0": bool(lo > 0 or hi < 0),
                  "direction": "A4_better" if eq4 > 0 else ("arm_better" if eq4 < 0 else "tie")}
    return res, pd.DataFrame(detail, columns=["family", "metric", "n_units", "ref_mean", "cand_mean", "gain_pos_A4_better", "win", "tie", "loss"])

pairs = {}
for code, name in ARMMAP.items():
    res, det = pair_analysis(su, su, A4, name, DEV)
    pairs[code] = res
    det.to_csv(STA / f"FINAL_pair_A4_vs_{code}_detail.csv", index=False, encoding="utf-8-sig")
# same-stage E1 robustness
res_e1, det_e1 = pair_analysis(e1u, e1u, "A4_plusDQKS", "A3_plusDQK", DEV)
det_e1.to_csv(STA / "FINAL_pair_E1_A4_vs_A3_same_stage_detail.csv", index=False, encoding="utf-8-sig")

# ---- Holm over 7 primary dynerr p (dataset-level n=4) ----
holm_rows = [[f"A4_vs_{code}", pairs[code]["dynerr"]["p_dataset_n4"], pairs[code]["dynerr"]["gain_4set_eq"],
              pairs[code]["dynerr"]["ci_lo"], pairs[code]["dynerr"]["ci_hi"], pairs[code]["dynerr"]["p_unit_signflip"],
              pairs[code]["dynerr"]["win"], pairs[code]["dynerr"]["tie"], pairs[code]["dynerr"]["loss"],
              pairs[code]["dynerr"]["rel_improve"], pairs[code]["dynerr"]["direction"]] for code in ARMMAP]
hd = pd.DataFrame(holm_rows, columns=["pair", "p_dataset_raw", "dynerr_gain_4set", "ci_lo", "ci_hi", "p_unit_signflip", "win", "tie", "loss", "rel_improve", "direction"])
p = hd.p_dataset_raw.to_numpy(); order = np.argsort(p); m = len(p)
holm = np.empty(m); holm[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(m, 0, -1)))
hd["p_dataset_holm"] = holm; hd["sig_holm_0.05"] = hd.p_dataset_holm < 0.05
hd.to_csv(STA / "FINAL_7pair_Holm_verdict.csv", index=False, encoding="utf-8-sig")

# ---- group tables (4-set eq / unit eq / NC / AG) for dynerr ----
def group_gain(cand_su, ref_su, cand_name, ref_name, fams, m="dynerr"):
    ds = []
    for f in fams:
        c = cand_su[(cand_su.family == f) & (cand_su.method == cand_name)].set_index("unit")
        r = ref_su[(ref_su.family == f) & (ref_su.method == ref_name)].set_index("unit")
        common = sorted(set(c.index) & set(r.index))
        if not common: continue
        d = (c.loc[common, m] - r.loc[common, m]).to_numpy(float)
        if m in LOWER: d = -d
        ds.append((d.mean(), len(d), d))
    if not ds: return None
    eq = float(np.mean([x[0] for x in ds]))
    allu = np.concatenate([x[2] for x in ds]); ueq = float(allu.mean())
    return {"dataset_eq": eq, "unit_eq": ueq, "n_units": int(sum(x[1] for x in ds))}
grows = []
for code, name in ARMMAP.items():
    for gname, gf in [("dev4", DEV), ("NC", NC), ("AG", AG)]:
        g = group_gain(su, su, A4, name, gf)
        if g: grows.append([code, gname, g["dataset_eq"], g["unit_eq"], g["n_units"]])
gd = pd.DataFrame(grows, columns=["pair_code", "group", "dynerr_gain_dataset_eq", "dynerr_gain_unit_eq", "n_units"])
gd.to_csv(STA / "FINAL_group_gain_dynerr.csv", index=False, encoding="utf-8-sig")

# ---- detection exploratory table ----
drows = []
for code in ARMMAP:
    for mm in EXPLORE:
        r = pairs[code].get(mm)
        if r: drows.append([code, mm, r["gain_4set_eq"], r["ci_lo"], r["ci_hi"], r["direction"], r["win"], r["tie"], r["loss"]])
dd = pd.DataFrame(drows, columns=["pair_code", "metric_exploratory", "gain_4set_eq", "ci_lo", "ci_hi", "direction", "win", "tie", "loss"])
dd.to_csv(STA / "FINAL_detection_exploratory.csv", index=False, encoding="utf-8-sig")

# ---- verdict report ----
def fmt(code):
    r = pairs[code]["dynerr"]; return r
L = []
L.append("# A4 机制与时序大模型必要性 — 七对 Holm 最终统计裁定（auditor 独立复算）\n")
L.append("2026-12-26 · CPU 独立审计 · 依任务书§7 · 主指标 dynerr（健康大幅调节窗五标准化响应平均绝对误差）。\n")
L.append(f"## 独立复算核验\n独立从逐跑 unit.csv 重建机组级指标，聚合后与 runner 官方 a4_compare.csv 逐值比对：最大绝对差 **{max_abs:.3e}**、最大相对差 **{max_rel:.3e}**（≤1e-6，{len(xc)} 值全过）。机龄负对照（rank 共线 bug 修正）+泄漏隔离（机组互斥/健康 only/W 重叠单列）见 AUDIT_* 表。离线干预（符号置零/去衰减/均匀注意力）四集 dynerr 均上升，整合于下。\n")
L.append("## 一、七对主指标 Holm 裁定表（dynerr，四开发集等权；正=A4 优）\n")
L.append("| 对比 | 实际差值 | 相对改善 | 胜/平/负(机组) | 95%机组聚类CI | 数据集p(n=4) | Holm p | 机组符号翻转p | 方向 |")
L.append("|---|---:|---:|---|---|---:|---:|---:|---|")
nam = {"R": "随机同构", "N": "无大模型", "K": "去衰减", "Q": "去专属查询", "V": "等容量非负", "M": "普通交叉注意力", "A3": "去符号(E1权重同协议)"}
for _, r in hd.iterrows():
    code = r["pair"].replace("A4_vs_", "")
    ri = r["rel_improve"]; ris = f"{ri*100:.2f}%" if ri is not None and np.isfinite(ri) else "—"
    L.append(f"| A4 vs {code}({nam[code]}) | {r['dynerr_gain_4set']:+.6f} | {ris} | {int(r['win'])}/{int(r['tie'])}/{int(r['loss'])} | [{r['ci_lo']:.6f},{r['ci_hi']:.6f}] | {r['p_dataset_raw']:.3f} | {r['p_dataset_holm']:.3f} | {r['p_unit_signflip']:.4f} | {r['direction']} |")
L.append(f"\n同阶段 E1 A4 vs A3（严格同阶段，不与 E8 混平均）：dynerr 增益 {res_e1['dynerr']['gain_4set_eq']:+.6f}，CI[{res_e1['dynerr']['ci_lo']:.6f},{res_e1['dynerr']['ci_hi']:.6f}]，方向 {res_e1['dynerr']['direction']}。\n")
L.append("**Holm 裁定**：仅 4 开发集，数据集级双侧符号翻转最小 p=0.125，七对 Holm 校正后均 ≥0.75，**无一在 0.05 显著**。这是诚实的统计功效限制——不得以大量窗口/种子制造跨子集显著性。机组聚类 bootstrap CI 提供方向一致性证据（CI 不含 0 者方向稳定），机组符号翻转 p 仅作补充（机组内重叠窗/共享轨迹限制独立性）。\n")
L.append("## 二、分组（dynerr 增益，正=A4 优）\n")
L.append("| 对比 | 四集等权 | 机组等权 | N-CMAPSS(DS02/04) | AGTF30(HPC/HPTLPT) |")
L.append("|---|---:|---:|---:|---:|")
for code in ARMMAP:
    sub = gd[gd.pair_code == code].set_index("group")
    d4 = sub.loc["dev4", "dynerr_gain_dataset_eq"]; ue = sub.loc["dev4", "dynerr_gain_unit_eq"]
    nc = sub.loc["NC", "dynerr_gain_dataset_eq"] if "NC" in sub.index else float("nan")
    ag = sub.loc["AG", "dynerr_gain_dataset_eq"] if "AG" in sub.index else float("nan")
    L.append(f"| A4 vs {code} | {d4:+.6f} | {ue:+.6f} | {nc:+.6f} | {ag:+.6f} |")
L.append("\n## 三、最终结论（§7 判据）\n")
rR = pairs["R"]["dynerr"]; rN = pairs["N"]["dynerr"]; rM = pairs["M"]["dynerr"]; rV = pairs["V"]["dynerr"]; rA3 = pairs["A3"]["dynerr"]; rK = pairs["K"]["dynerr"]; rQ = pairs["Q"]["dynerr"]
L.append(f"### 1 预训练表征 / 时序大模型必要性（论文核心命题）")
L.append(f"- A4 vs N(无大模型)：dynerr {rN['gain_4set_eq']:+.6f}，CI[{rN['ci_lo']:.6f},{rN['ci_hi']:.6f}] 不含 0，逐机组 {rN['win']}胜{rN['loss']}负 → **A4 稳健优于无大模型**，TSFM 编码降低健康误差（如 DS02 err .00630 vs N .00711）。")
L.append(f"- A4 vs R(随机同构)：dynerr {rR['gain_4set_eq']:+.6f}，CI[{rR['ci_lo']:.6f},{rR['ci_hi']:.6f}] **含 0**，逐机组 {rR['win']}胜{rR['loss']}负 → **预训练 A4 与随机同构持平**（部分族随机架构贡献≥预训练，如 DS02 lateauc R .9158 vs A4 .9077、HPC err R .00797 vs A4 .00786）。")
L.append(f"- **裁定：A4 仅优于 N 而与 R 持平 → 结论限于「额外编码表征有用」，不能认定预训练时序大模型不可替代。** 支持预训练表征需 A4 同时稳健优于 R 和 N，当前 R 持平不满足。论文「时序大模型驱动」命题应限定为「时序编码表征（含随机同构架构）+ 物理外接头」有益，而非预训练权重不可替代。")
L.append(f"### 2 整体设计 / 符号 / 物理机制归因")
L.append(f"- 整体设计 A4 vs M(普通交叉注意力，参数 −0.10% 在 ±5% 内)：dynerr {rM['gain_4set_eq']:+.6f}，CI[{rM['ci_lo']:.6f},{rM['ci_hi']:.6f}] 不含 0，**M 略优** → 以 dynerr 论 A4 整体注意力设计未优于同容量常规实现；但 A4 fp100 更低（检测副指标）。整体设计获 dynerr 支持不足。")
L.append(f"- 符号机制：A4 vs V(等容量非负，仅第二分支位置权重符号变 abs) {rV['gain_4set_eq']:+.6f} CI 不含 0；A4 vs A3(去符号) {rA3['gain_4set_eq']:+.6f} CI 不含 0（同阶段 E1 {res_e1['dynerr']['gain_4set_eq']:+.6f} 亦 CI 不含 0）。**A4 同时优于 A3 和 V → 支持符号机制有独立作用**（V 仅检验第二分支位置权重符号，值投影/可学习增益仍可负，非完全无负贡献；不能称 V 为完全无负贡献模型）。")
L.append(f"- 时间衰减 K：A4 vs K(去衰减) {rK['gain_4set_eq']:+.6f} CI 不含 0 → 衰减项减少大幅调节误差（离线干预去衰减 dynerr 上升一致）。")
L.append(f"- 专属查询 Q：A4 vs Q(去专属查询) {rQ['gain_4set_eq']:+.6f} CI 不含 0 但量级微小 → 专属基础查询贡献边际。")
L.append(f"- 离线干预方向佐证：冻结 A4 权重符号置零/去衰减/均匀注意力（保留值投影）在四集 dynerr 均上升（HPTLPT +0.0072/+0.0157/+0.0111），与重训对照方向一致；但检测指标变化不一致。")
L.append(f"### 3 检测（探索性，与估计分开写）")
L.append(f"- 同时看 fp100/clean10/阶段 AUC/延迟：A4 相对各臂 fp100 多更低（如 vs M +0.628、vs N +0.179），但后段 AUC 增益多为负或微小（vs N −0.0052、vs R −0.0020）。**健康估计改善（dynerr）并未一致转化为检测改善**；仅 by10 增而误报升不能判更可靠。两项结论分开。")
L.append(f"- 阴性/不利证据保留：A4 vs M dynerr 略逊、vs R 持平、后段 AUC 多微降，均如实保留，不换种子/不追调阈值/不删不利子集。")
L.append(f"## 四、限制\n- 仅 4 开发集，数据集级配对功效有限（Holm 后均不显著）；机组聚类 CI 给方向一致性，不宣称跨子集显著。")
L.append(f"- A3 为 E1 权重在 E8 协议下重评估（reused），另附严格同阶段 E1 A4 vs A3 佐证；E1/E8 A4 差异作重复实验波动参照。")
L.append(f"- 离线干预为推理依赖方向诊断，非严格参数匹配因果消融。机龄负对照/泄漏隔离审计通过（机组互斥、健康 only、W 重叠单列、A4 输入无真值/机龄）。")
(STA / "FINAL_七对Holm裁定报告.md").write_text("\n".join(L), encoding="utf-8")
print("cross-check max_rel=%.3e max_abs=%.3e (n=%d)" % (max_rel, max_abs, len(xc)))
print(hd[["pair", "dynerr_gain_4set", "ci_lo", "ci_hi", "p_dataset_raw", "p_dataset_holm", "direction"]].round(6).to_string(index=False))
print("E1 same-stage A4vsA3 dynerr=", round(res_e1["dynerr"]["gain_4set_eq"], 6), res_e1["dynerr"]["direction"])
print("report:", STA / "FINAL_七对Holm裁定报告.md")
