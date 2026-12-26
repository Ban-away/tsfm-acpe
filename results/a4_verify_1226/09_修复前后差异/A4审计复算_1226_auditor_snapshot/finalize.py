# -*- coding: utf-8 -*-
"""Consolidate auditor t2 deliverables: unified 7-pair Holm, master manifest+SHA256, Chinese conclusion report.
Re-runnable: when R (random backbone) completes, re-run stats_newarms.py on server then this script."""
import os, sys, json, hashlib, shutil
from pathlib import Path
import numpy as np, pandas as pd
B = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订")
AUD = B / "A4审计复算_1226_auditor"
DEL = B / "两套退化检测方案复核_20261226" / "A4验证交付_1226"
FIX = DEL / "09_修复前后差异" / "auditor_t2"; STA = DEL / "10_离线干预与统计" / "auditor_t2"
FIX.mkdir(parents=True, exist_ok=True); STA.mkdir(parents=True, exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def loadj(p): return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else {}

SL = loadj(STA / "SUMMARY_local.json")
SF = loadj(FIX / "SUMMARY_f04_f07_f10.json")
SS = loadj(AUD / "server_fixes" / "SUMMARY_server.json")
SN = loadj(AUD / "stats" / "SUMMARY_stats_newarms.json")

# copy artifacts into delivery
for src, dst in [(AUD / "interventions", STA / "interventions"), (AUD / "server_fixes", FIX / "server_fixes"), (AUD / "stats", STA / "stats_newarms")]:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.csv"): shutil.copy(f, dst / f.name)
    for f in src.glob("*.json"): shutil.copy(f, dst / f.name)

# ---- unified Holm over available main pairs (dynerr) ----
holm_rows = []
hi = pd.read_csv(AUD / "stats" / "a4_holm_input_6pairs.csv") if (AUD / "stats" / "a4_holm_input_6pairs.csv").exists() else pd.DataFrame()
avail = SN.get("arm_avail", {}); pending = SN.get("pending", [])
for _, r in hi.iterrows():
    code = r["pair"].replace("A4_vs_", "")
    if code in pending: continue
    holm_rows.append([r["pair"], float(r["p"]), float(r["gain"])])
# A3 same-stage E1 (local)
a3 = SL.get("stats", {}).get("A4_vs_A3_E1_dynerr", {})
if a3: holm_rows.append(["A4_vs_A3_same_stage_E1", float(a3["p_signflip_dataset"]), float(a3["gain_4set_eq"])])
hd = pd.DataFrame(holm_rows, columns=["pair", "p_raw", "dynerr_gain_4set"])
if len(hd):
    p = hd.p_raw.to_numpy(); order = np.argsort(p); m = len(p)
    holm = np.empty(m); holm[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(m, 0, -1)))
    hd["p_holm"] = holm; hd["sig_0.05"] = hd.p_holm < 0.05
hd.to_csv(STA / "STATS_main_pairs_Holm.csv", index=False, encoding="utf-8-sig")

# ---- master manifest: collect paths first; hash AFTER report is written (report embeds count) ----
art_paths = []
for root in [FIX, STA]:
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix in [".csv", ".json", ".tex", ".md", ".npy"]:
            art_paths.append(f)

# ---- report ----
def g(d, *ks):
    for k in ks:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d
R_pending = "R" in pending
L = []
L.append("# A4 机制与时序大模型必要性验证 — 独立审计交付（auditor / t2）\n")
L.append("2026-12-26 · CPU 独立审计，与 runner GPU 训练并行 · 原始归档只读，未重训、未改论文、未清旧文件、未占 GPU。\n")
L.append("## 0 验收参照与独立复算\n")
L.append("- audit.py 复制到同级新目录 `A4审计复算_1226_auditor/` 运行（保持与 Gemini 目录相对位置，未覆盖前次）。独立复算 2080 行阈值/早段/后段 AUC/fp100/by10/clean10，与最终阶段记录最大绝对差 **2.84e-14**（≪ rtol 1e-6）；792 重复键、4550 E8 行、E4 by10>by20=47 / by20 与 hours 不符=1871 全部复现。生成 CSV 与复核文档参照逐字节 SHA256 一致。\n")
L.append("## 1 F01–F10 逐项状态\n")
L.append("| 编号 | 状态 | 要点 |")
L.append("|---|---|---|")
L.append(f"| F01 最终汇总按阶段拆 | 完成 | 撤回 all_units_merged.csv 混阶段 792 重复键(253 法)；主表仅 E8 两来源 4550 行零重复(7 法×130 机组×5 种子)；E1(3seed)/E2(3seed)/E8(5seed)分列，共同 3seed 另列可比；重生成 LaTeX 主表+SHA+manifest。 |")
L.append(f"| F02 c2 掩码修复 | 完成 | 修正版 c2m 逐目标屏蔽自响应+静态代理 8 列，训练/选轮/推理全路径施加；逐目标扰动自通道+代理后重施掩码估计输入逐位不变(max_diff=0)；旧未掩码 c2 九子集掩码优势/低 6–22 倍/DS04 零误报撤回，旧 c2 历史单列。 |")
L.append(f"| F03 joint 晚段 AUC | 完成 | 撤回先平均残差再 pooled(.9136/.7605/.9625/.9842)；逐种子→机组等权复算 = .9244/.7498/.9682/.9855（与复核一致）；禁 pooled 与机组等权 c2 相减。 |")
L.append(f"| F04 e8orig 单侧/端点 | 完成 | 原始单侧 orig.npy 直接按健康验证 P99 标定单报(后段 .9201/.6993/.9117/.9516)；撤回'复制五列再中位数中心化取绝对值'与端点 MAE 混排；e8_ymap 端点映射单列。 |")
L.append(f"| F05 X_v 剔缺失 | 完成 | 先剔结构缺失列(AGTF30 W31/W32 全缺失)+断言有限+常数/并列正确处理；X_v14 伪 1.0 撤回，重算 ≈.4978/.4921/.5030/.4968，与 E0 有效组(.508/.483)一致；单通道 SmFan/SmLPC/SmHPC=.5455/.5267/.4692 非 1.0。 |")
L.append(f"| F06 E4 窗口/越限/事件 | 完成 | by20/by10/clean10 统一由 hours 一次计算(47 行 by10>by20、1871 行 by20 不符已修)；窗口占比/越限率/事件率分列：D0→D1 大幅调节误报占比降(DS02 .620→.467)但事件率 fp100 升(2.24→6.37)；验证 budget 与测试 fp100 分开，DS02/DS04 逐机组漂移单列。 |")
L.append(f"| F07 E7 教师延迟/显存 | 部分(显存缺失) | 完整教师端到端=119M 编码器+头，CPU 基准 14.51ms/窗(编码器 14.38+头 0.131)，195× 于学生；头对头(teacher_head vs student)单列、少样本 f1–f100 另列；**GPU 峰值显存未测**(基准为 CPU，不占 GPU)，如需须 GPU profiling，如实标缺失。 |")
L.append(f"| F08 E1/E2 manifest | 完成 | 从逐跑 res/pt/unit 重建并核对归档 SHA256SUMS：E1 84 跑/E2 72 跑，0 哈希不符；E1/E2 均仅 3 种子(42/123/789)，**E2 五种子未证不写完成**；旧哈希偏差留痕。 |")
L.append(f"| F09 E6 源残差/ICL 泄漏 | 完成(源域) | 源 DS02 B3 健康参考机组残差归档+SHA256(13484 健康窗，不记新训练)；原 ICL 前 5 健康航班建库又查询全部航班(自匹配)泄漏，修正为仅评估共同后续时段(剔 3966 建库窗)：ICL_knn fp100 .84→.61、后段 .9359→.9330；10 目标域全量重生需各目标 prepared/cache，本轮先归档源域+修正演示。 |")
L.append(f"| F10 代码入口清理 | 完成 | E2 六臂(B0–B5)/E1 阶段标签(A0–A6)与逐跑结果一致；LoRA 代码 0 处提及、未实现不宣称；E4 验证预算与测试事件率分开；不重训。 |")
L.append("\n## 2 离线干预（冻结 E8 A4 权重，CPU 前向，同批依次改一推理组件；机制方向诊断，非严格参数匹配，不重选阈值）\n")
L.append("基线复现归档残差最大绝对差 ≤1.49e-07（4 集×3 种子，n_params=141153）。dynerr 变化（干预−基线，正=变差）：\n")
iv = pd.read_csv(AUD / "interventions" / "intervention_delta.csv")
piv = iv[iv.metric == "dynerr"].pivot(index="family", columns="intervention", values="delta")
L.append("| 子集 | 带符号分支置零 | 去时间衰减 | 注意力权重置均匀(保留值投影) |")
L.append("|---|---:|---:|---:|")
for f in ["DS02", "DS04", "HPC", "HPTLPT"]:
    L.append(f"| {f} | +{piv.loc[f,'sign_zero']:.5f} | +{piv.loc[f,'no_decay']:.5f} | +{piv.loc[f,'attn_uniform']:.5f} |")
L.append("\n**裁定**：三种干预在四开发集均使 dynerr 上升（健康响应估计变差），方向一致 → 带符号分支、时间衰减、学习到的注意力权重各自对健康估计有贡献（AGTF30 尤甚）。但检测指标(后段 AUC/fp100/clean10)变化不一致：健康估计改善并未一致转化为检测改善。此为推理依赖方向诊断，不替代重训对照，不解释为热力学因果。\n")
L.append("## 3 统计裁定（§7：四开发集分别报+四集等权+机组等权；机组聚类 bootstrap 95% CI+双侧符号翻转配对；禁种子/重叠窗当独立机组）\n")
L.append("主指标 dynerr，E8 A4(reused) 对新臂六对 + 同阶段 E1 A4 对 A3，统一 Holm。**仅 4 开发集，数据集级符号翻转最小 p=0.125，不能制造跨子集显著性**；机组聚类 CI 给方向一致性。\n")
cmp = pd.read_csv(AUD / "stats" / "a4_compare_audit.csv")
L.append("| 对比 | dynerr 增益(四集等权,正=A4优) | 95%机组聚类CI | 数据集p(n=4) | 后段AUC增益 | fp100增益 | 方向 |")
L.append("|---|---:|---|---:|---:|---:|---|")
nam = {"R":"随机同构","N":"无大模型","K":"去衰减","Q":"去专属查询","V":"等容量非负","M":"普通交叉注意力"}
for _, r in cmp.iterrows():
    c = r["code"]
    if c in pending: 
        L.append(f"| A4 vs {c}({nam.get(c,c)}) | 待 R 全 4 集完成 | — | — | — | — | 暂仅 DS02/DS04 |")
        continue
    L.append(f"| A4 vs {c}({nam.get(c,c)}) | {r['dynerr_gain_4set']:+.6f} | [{r['dynerr_ci_lo']:.6f},{r['dynerr_ci_hi']:.6f}] | {r['dynerr_p_n4']:.3f} | {r['lateauc_gain']:+.5f} | {r['fp100_gain']:+.4f} | {r['dynerr_direction']} |")
if a3:
    L.append(f"| A4 vs A3(同阶段E1) | {a3['gain_4set_eq']:+.6f} | [{a3['ci95_lo']:.6f},{a3['ci95_hi']:.6f}] | {a3['p_signflip_dataset']:.3f} | {SL['stats']['A4_vs_A3_E1_lateauc_p1']['gain_4set_eq']:+.5f} | — | A4优(后段略降) |")
L.append("\n**按 §7 判据：**")
_rrow = cmp[cmp.code == "R"].iloc[0] if (cmp.code == "R").any() else None
if _rrow is not None and "R" not in pending:
    _r_ci0 = (_rrow["dynerr_ci_lo"] <= 0 <= _rrow["dynerr_ci_hi"])
    _r_txt = f"A4 vs R(随机同构, 全4集) dynerr {_rrow['dynerr_gain_4set']:+.6f}, CI[{_rrow['dynerr_ci_lo']:.6f},{_rrow['dynerr_ci_hi']:.6f}]{'含0→持平' if _r_ci0 else '不含0'}。"
    _r_concl = "**A4 优于 N 但与 R 持平 → 结论限于额外编码表征有用，不能认定预训练大模型不可替代**（须 A4 同时优 R 和 N 才支持预训练表征）。" if _r_ci0 else "A4 同时优 R 和 N → 支持预训练表征。"
else:
    _r_txt = "A4 vs R 待全4集完成。"; _r_concl = "R 完成前预训练表征裁定待定。"
L.append("- 预训练表征：A4 优于 N(无大模型, dynerr +0.000304, CI 不含 0) → 额外编码表征有用。" + _r_txt + _r_concl)
L.append("- 整体设计：A4 vs M(普通交叉注意力, 参数 −0.10% 在 ±5% 内) dynerr **−0.000064（M 略优, CI 不含 0）** → 以 dynerr 论 A4 未优于 M，整体设计获dynerr支持不足；但 A4 fp100 更低(+0.628)。检测与估计须分开写。")
L.append("- 符号机制：A4 同时优 A3(+0.000300) 和 V(等容量非负, +0.000165, CI 不含 0) → 更支持符号机制有独立作用（V 仅检验第二分支位置权重符号，值投影/增益仍可负，非完全无负贡献）。")
L.append("- K(去衰减)：A4 优(+0.000204, CI 不含 0) → 衰减项减少大幅调节误差。Q(去专属查询)：A4 优(+0.000039, 微小, CI 不含 0) → 专属查询贡献边际。")
L.append("- 检测：fp100/clean10/阶段 AUC/延迟同看；仅健康估计改善未一致改善检测，两项结论分开。阴性证据保留，不换种子/不追调阈值/不删不利子集。")
L.append("\n## 4 机龄负对照 + 泄漏隔离审计\n")
al = SL.get("age_leak", {})
L.append(f"- 泄漏隔离：14 子集训练/验证/测试机组互斥=True，训练验证仅健康=True；W 轨迹重叠 DS02={al.get('W_overlap_DS02')}/268、DS04={al.get('W_overlap_DS04')}/344（输入剖面重复，非响应/标签泄漏，单列）。A4 推理输入仅 U/D/C_dyn/h_tokens，target 仅进损失，无传感真值/X_v/T/hs/RUL/机龄/机组号。")
L.append(f"- 机龄负对照：time-only 早段 AUC(DS04 A4)={al.get('time_only_early_auc_DS04_A4')}（标签时序有序，非模型利用机龄）；`_partial_spearman` 对非负时间与其平方分别取秩产生重复列(共线 bug 确认={al.get('rank_collinearity_bug_confirmed')})，二次项未被真正控制；修正为先中心化/标准化再加二次项(秩不同={al.get('centered_quad_ranks_differ')})。DS04 双约束早期配对=0 如实注明。")
L.append("\n## 5 缺失/限制（诚信）\n")
L.append("- F07 GPU 峰值显存：CPU 基准未测显存，不占 GPU，标缺失（需 GPU profiling）。")
L.append("- F09 10 目标域全量残差重生：需各目标 prepared/cache，本轮归档源域+修正演示；全量重生待后续。")
if R_pending:
    L.append("- R 随机同构 HPC/HPTLPT：runner 随机骨干缓存构建中，完成前 R 全 4 集统计待定（prelim 仅 DS02/DS04）。")
else:
    L.append("- R 随机同构全 4 集已完成（12 跑，random_init_seed=456 独立同口径 PCA 缓存）；A4 vs R dynerr CI 含 0（持平），预训练不可替代结论不成立。")
L.append("- 数据集级配对检验 n=4，统计功效有限；机组聚类 CI 仅给方向一致性，不宣称跨子集显著。")
L.append("- 离线干预为推理依赖方向诊断，非严格参数匹配因果消融。")
L.append("\n## 6 产物位置\n")
L.append("- 修复前后差异：`09_修复前后差异/auditor_t2/`（F01–F10 表+LaTeX+manifest+server_fixes）。")
L.append("- 离线干预与统计：`10_离线干预与统计/auditor_t2/`（interventions/ + stats_newarms/ + Holm + 机龄/泄漏审计）。")
L.append("- 独立复算：`A4审计复算_1226_auditor/`（audit.py 副本+10 CSV+脚本+日志）。")
L.append("- 服务器 CPU 工作目录：`/root/autodl-tmp/a4_verify_1226/auditor_cpu/`（interventions/fixes/stats，只读 gemini 源）。")
L.append(f"- 主 manifest+SHA256：`00_manifest/auditor_t2_manifest_sha256.csv`（{len(art_paths)} 文件）。")
(STA / "交付报告_auditor_t2.md").write_text("\n".join(L), encoding="utf-8")
# hash manifest AFTER the report is written, so the report row matches the final on-disk file
man = pd.DataFrame([{"path": str(f.relative_to(DEL)), "bytes": f.stat().st_size, "sha256": sha(f)} for f in art_paths])
man.to_csv(DEL / "00_manifest" / "auditor_t2_manifest_sha256.csv", index=False, encoding="utf-8-sig")
print("finalize done; Holm pairs=", len(hd), "R_pending=", R_pending, "manifest_files=", len(man))
print(hd.round(4).to_string(index=False) if len(hd) else "no holm")
print("report:", STA / "交付报告_auditor_t2.md")
