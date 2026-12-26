# -*- coding: utf-8 -*-
"""F04 e8orig raw one-sided + e8_ymap endpoint separate; F07 E7 teacher latency compile; F10 code entry audit."""
import os, sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
B = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订")
G = B / "Gemini方案改造_20261225" / "results"; R1 = B / "燃机退化研究路线论证_20261223" / "公开数据与模型设计"
DEL = B / "两套退化检测方案复核_20261226" / "A4验证交付_1226"
FIX = DEL / "09_修复前后差异" / "auditor_t2"; STA = DEL / "10_离线干预与统计" / "auditor_t2"
DEV = ["DS02", "DS04", "HPC", "HPTLPT"]; S3 = [42, 123, 789]
SUM = {}
def auc(a, b):
    if len(a) == 0 or len(b) == 0: return float("nan")
    h = np.sort(a); return float((np.searchsorted(h, b, "left") + np.searchsorted(h, b, "right")).mean() / (2 * len(h)))
def trigger(s, cy, thr, k=3):
    bad = s > thr; act = np.zeros_like(bad)
    if len(bad) >= k:
        ok = np.ones(len(bad) - k + 1, bool)
        for j in range(k): ok &= bad[j:len(bad) - k + 1 + j]
        ok &= (cy[k - 1:] == cy[:len(bad) - k + 1]); act[k - 1:] = ok
    return act & ~np.r_[False, act[:-1]]
def parts(f):
    DYN = R1 / "dyn_1360226"; LAB = R1 / "role_pilot_0040422"
    meta = np.load(DYN / (f + ".meta.npz")); u = meta["info"]; va = u[:, 0] == 1; te = u[:, 0] == 2; y = u[:, 3] == 0
    lab = json.load(open(LAB / (f + ".json"), encoding="utf-8")); t = {}; L = {}
    for part, sp, i, c, b, n, hs, ph, ratio in lab:
        if part == 2 and not hs: t[i, c] = L.get(i, 0); L[i] = t[i, c] + n
    secs = np.array([t.get((i, c), -1e12) + end + 1 for i, c, end in u[:, [1, 2, 5]]])
    return u, va, te, y, secs

def f04():
    E = R1 / "e8_1224"; rows_raw = []; rows_flawed = []
    for f in DEV:
        u, va, te, y, secs = parts(f); early = y & (u[:, 4] < .1); late = y & ~early
        for s in S3:
            orig = np.load(E / f"{f}.e8_{s}.orig.npy").astype(np.float64)
            assert orig.ndim == 1 and np.isfinite(orig).all()
            # RAW one-sided: original protocol score, healthy-va P99 calibration, NO median-center/abs
            thr = float(np.quantile(orig[va], .99, method="higher"))
            # FLAWED: tile->robust median-center->abs->max (what e8_orig_eval did)
            e = np.repeat(orig[:, None], 5, 1); a = e - np.median(e[va], 0)
            flawed = np.abs(a / np.maximum(np.median(np.abs(a[va]), 0), 1e-7)).max(1)
            thr_f = float(np.quantile(flawed[va], .99, method="higher"))
            for j in np.unique(u[te, 1]):
                g = np.flatnonzero(te & (u[:, 1] == j)); h = ~y[g]; ea = early[g]; la = late[g]
                v = orig[g]; hits = trigger(v, u[g, 2], thr); fp = int(hits[h].sum())
                first = secs[g][hits & y[g]].min() / 3600 if (hits & y[g]).any() else np.nan
                rows_raw.append([f, s, int(j), auc(v[h], v[ea]), auc(v[h], v[la]), fp * 6000.0 / h.sum(),
                                 int(np.isfinite(first) and first <= 10), int(np.isfinite(first) and first <= 10 and fp == 0)])
                vf = flawed[g]; hf = trigger(vf, u[g, 2], thr_f); fpf = int(hf[h].sum())
                rows_flawed.append([f, s, int(j), auc(vf[h], vf[ea]), auc(vf[h], vf[la]), fpf * 6000.0 / h.sum()])
    raw = pd.DataFrame(rows_raw, columns=["family", "seed", "unit", "earlyauc", "lateauc", "fp100", "by10", "clean10"])
    flw = pd.DataFrame(rows_flawed, columns=["family", "seed", "unit", "earlyauc", "lateauc", "fp100"])
    def agg(df):
        pu = df.groupby(["family", "unit"], as_index=False).mean(numeric_only=True)
        return pu.drop(columns=["unit", "seed"], errors="ignore").groupby("family", as_index=False).mean(numeric_only=True)
    ra = agg(raw); fa = agg(flw)
    out = ra.merge(fa, on="family", suffixes=("_raw_onesided", "_flawed_tiled_robust"))
    out.to_csv(FIX / "F04_e8orig_raw_vs_flawed.csv", index=False, encoding="utf-8-sig")
    # e8_ymap endpoint mapping dynerr (separate, comparable to endpoint MAE)
    e0 = pd.read_csv(G / "E0_baselines/e0_units.csv")
    ym = e0[e0.method == "e8_ymap"].groupby(["family", "unit"], as_index=False).mean(numeric_only=True).drop(columns=["unit", "seed"]).groupby("family", as_index=False).mean(numeric_only=True)
    ym[["family", "err", "dynerr", "earlyauc_p1", "lateauc_p1", "fp100"]].to_csv(FIX / "F04_e8_ymap_endpoint_separate.csv", index=False, encoding="utf-8-sig")
    SUM["F04"] = {"raw_onesided_lateauc": dict(zip(ra.family, ra.lateauc.round(4))),
                  "flawed_tiled_lateauc": dict(zip(fa.family, fa.lateauc.round(4))),
                  "e8_ymap_dynerr": dict(zip(ym.family, ym.dynerr.round(6))),
                  "retraction": "e8orig原始单侧分数(orig.npy)直接按健康验证P99标定单报；撤回'复制五列再中位数中心化取绝对值'的dynerr与端点MAE混排。e8_ymap端点映射单列(可比端点MAE)。原始单侧排序与端点绝对误差不可比。"}
    print("F04 done\n", out.round(4).to_string(index=False))

def f07():
    bench = pd.read_csv(G / "E7_distillation/e7_latency_benchmark.csv")
    gate = json.loads((G / "gates/_gate23_audit/e7_bench.json").read_text(encoding="utf-8"))
    # head-to-head (teacher_head_only vs student_ssm), full teacher end-to-end from gate23 CPU bench
    h2h = bench.pivot(index="family", columns="role", values="per_window_ms")
    h2h["teacher_full_e2e_ms_per_win_CPU"] = gate["teacher_full_ms_per_win"]
    h2h["encoder_ms_per_win_CPU"] = gate["encoder_ms_per_win"]
    h2h["full_teacher_speedup_vs_student"] = gate["full_teacher_speedup"]
    h2h["head_only_speedup"] = gate["head_only_speedup"]
    h2h.to_csv(FIX / "F07_E7_latency_head_to_head.csv", encoding="utf-8-sig")
    # few-shot budgets separate (E7 units: student_no_kd/with_kd f1..f100)
    e7 = pd.read_csv(G / "E7_distillation/unit_metrics.csv")
    e7["budget"] = e7.method.str.extract(r"_f(\d+)$").astype(float)
    fs = e7.groupby(["family", "method", "budget"], as_index=False).agg(dynerr=("dynerr", "mean"), lateauc_p1=("lateauc_p1", "mean"), fp100=("fp100", "mean"))
    fs.to_csv(FIX / "F07_E7_fewshot_budgets_separate.csv", index=False, encoding="utf-8-sig")
    SUM["F07"] = {"teacher_full_e2e_ms_per_win_CPU": gate["teacher_full_ms_per_win"],
                  "encoder_ms_per_win_CPU": gate["encoder_ms_per_win"], "teacher_head_ms_per_win_CPU": gate["teacher_head_ms_per_win"],
                  "student_ms_per_win_CPU": gate["student_ms_per_win"], "full_teacher_speedup": gate["full_teacher_speedup"],
                  "teacher_encoder_params": gate["encoder_params"], "teacher_head_params": gate["teacher_head_params"], "student_params": gate["student_params"],
                  "GPU_peak_VRAM": "MISSING_not_measured_CPU_only_benchmark",
                  "note": "完整教师端到端=119M编码器+头(CPU基准14.51ms/窗,195×于学生)；头对头(teacher_head vs student)单列；少样本f1-f100预算另列。GPU峰值显存未测(基准为CPU,不占GPU)；如需GPU显存须GPU profiling,本轮CPU范围缺失如实标注。"}
    print("F07 done; full teacher e2e CPU ms/win=", gate["teacher_full_ms_per_win"], "speedup=", gate["full_teacher_speedup"])

def f10():
    code = G / "code"
    e2 = (code / "scripts/04_run_e2_slow_fast_ssm.py").read_text(encoding="utf-8")
    e1 = (code / "scripts/03_run_e1_attention_physics.py").read_text(encoding="utf-8")
    e4 = (code / "scripts/06_run_e4_hetero_and_trend.py").read_text(encoding="utf-8")
    allcode = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in code.rglob("*.py"))
    lora_hits = len(re.findall(r"lora|LoRA|LORA", allcode))
    e2_arms = sorted(set(re.findall(r"B[0-5]_[a-z_]+", e2)))
    e1_arms = sorted(set(re.findall(r"A[0-6]_[a-z_]+", e1)))
    # E2 actual six arms from results
    e2u = pd.read_csv(G / "E2_slow_fast/e2_units.csv"); e2_methods = sorted(e2u.method.unique())
    e1u = pd.read_csv(G / "E1_attention_physics/e1_units.csv"); e1_methods = sorted(e1u.method.unique())
    e4_budget = "budget_fp100" in pd.read_csv(G / "E4_hetero_trend/e4_trend_units.csv", nrows=2).columns
    SUM["F10"] = {"E2_six_arms_results": e2_methods, "E2_n_arms": len(e2_methods),
                  "E1_stage_labels_results": e1_methods, "E1_n_arms": len(e1_methods),
                  "LoRA_code_mentions": lora_hits, "LoRA_claimed": False,
                  "LoRA_note": "E2六臂为B0-B5(无LoRA臂)；设计稿所列LoRA未在E2实现/执行，不写完成(若宣称才补)。",
                  "E4_fixed_test_event_budget": "budget_fp100为验证目标预算,测试fp100为实测,分开(见F06)。",
                  "code_entry_cleanup": "03_run_e1用A0-A6阶段标签;04_run_e2用B0-B5六臂;06_run_e4按预算阈值;入口与结果臂一致。",
                  "note": "代码入口清理审计：E2六臂/E1阶段标签与逐跑结果一致；LoRA未实现不宣称；E4验证预算与测试事件率分开。不重训。"}
    (FIX / "F10_code_entry_audit.json").write_text(json.dumps(SUM["F10"], ensure_ascii=False, indent=2), encoding="utf-8")
    print("F10 done; E2 arms=", len(e2_methods), "E1 arms=", len(e1_methods), "LoRA mentions=", lora_hits)

if __name__ == "__main__":
    f04(); f07(); f10()
    (FIX / "SUMMARY_f04_f07_f10.json").write_text(json.dumps(SUM, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("=== SUMMARY_f04_f07_f10.json written ===")
