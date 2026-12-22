# -*- coding: utf-8 -*-
"""T32 DS08c no_s42 ep69真实发散FAILED审计（CPU只读，不重训不开跑）。
审计：loss_curve/kl_curve/diverged_epoch/outer_exit/逐窗键/训练统计哈希；no-film不稳定根因（对比full_s42收敛）。
"""
import os, sys, io, json
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(os.path.dirname(BASE))
R4 = os.path.join(RES, "主配置消融_20261217", "T21_noncross_round4_N1")
OUT = BASE
os.makedirs(OUT, exist_ok=True)

fail = json.load(open(os.path.join(R4, "per_seed", "nc_DS08c_no_s42.FAILED.json"), encoding="utf-8"))
outer = json.load(open(os.path.join(R4, "per_seed", "nc_DS08c_no_s42.outer_exit.json"), encoding="utf-8"))
full = json.load(open(os.path.join(R4, "per_seed", "nc_DS08c_full_s42.json"), encoding="utf-8"))
fcfg = json.load(open(os.path.join(R4, "configs", "nc_DS08c_full_s42.json"), encoding="utf-8"))

def curve_stats(lc):
    a = np.array([x for x in lc if x is not None and np.isfinite(x)], dtype=float)
    return {"len": len(lc), "n_finite": int(len(a)), "n_nan": int(sum(1 for x in lc if x is None or not np.isfinite(x))),
            "max_finite": float(a.max()) if len(a) else None,
            "argmax_finite": int(np.argmax([x if (x is not None and np.isfinite(x)) else -np.inf for x in lc])) + 1 if len(a) else None,
            "last5": lc[-5:]}

no_lc = fail.get("loss_curve", []); no_kl = fail.get("kl_curve", [])
full_lc = full.get("loss_curve", []); full_kl = full.get("kl_curve", [])
audit = {
    "arm": "nc_DS08c_no_s42", "dataset": "DS08c", "seed": 42,
    "status": fail.get("status"), "diverged_epoch": fail.get("diverged_epoch"),
    "final_loss": fail.get("final_loss"),
    "args": fail.get("args", {}),
    "no_film": fail.get("args", {}).get("no_film"), "head_clip": fail.get("args", {}).get("head_clip"),
    "strict_stats_enabled": fail.get("args", {}).get("strict_stats"),
    "loss_curve_stats": curve_stats(no_lc), "kl_curve_stats": curve_stats(no_kl),
    "outer_exit": outer,
    "full_s42_comparison": {
        "converged": full.get("converged"), "final_loss": full.get("final_loss"),
        "composite5": (full.get("p1a_eval") or {}).get("composite5"),
        "loss_curve_stats": curve_stats(full_lc), "kl_curve_stats": curve_stats(full_kl),
        "train_windows": fcfg.get("train_windows"), "val_windows": fcfg.get("val_windows"),
        "test_windows": fcfg.get("test_windows"),
        "strict_stats_sha256": fcfg.get("strict_stats", {}).get("stats_sha256"),
        "head_clip": fcfg.get("head_clip")},
    "per_window_keys": {
        "no_s42_raw_scores_exists": os.path.exists(os.path.join(R4, "raw_scores", "nc_DS08c_no_s42.npz")),
        "full_s42_npz_keys": list(np.load(os.path.join(R4, "raw_scores", "nc_DS08c_full_s42.npz")).files),
        "note": "no_s42发散于ep69训练阶段,未进入评测,无逐窗raw_scores;full_s42收敛含完整逐窗键"},
    "training_stats_hash_note": "no_s42 FAILED.args含strict_stats=True但未单独存stats_sha256;同数据集DS08c同协议strict-stats哈希见full_s42 config ada5e9dc…(no_s42用同DS08c划分/统计口径);no_s42 config未单独归档(仅full config),哈希一致性按同数据集同strict-stats协议推定,须runner确认no_s42实际stats哈希",
}
# 根因分析
no_spike_ep = audit["loss_curve_stats"]["argmax_finite"]
full_spike_ep = audit["full_s42_comparison"]["loss_curve_stats"]["argmax_finite"]
audit["root_cause_analysis"] = {
    "summary": "no-film臂DS08c s42于ep69真实发散(loss ep68=356.65→ep69=nan,KL同步nan);full臂同种子收敛(final_loss 6.76,comp5 0.9178)但训练中亦出现大幅瞬态峰值(loss max 11768)后恢复",
    "no_film_diverged_epoch": fail.get("diverged_epoch"),
    "no_loss_peak_finite": audit["loss_curve_stats"]["max_finite"],
    "full_loss_peak_finite": audit["full_s42_comparison"]["loss_curve_stats"]["max_finite"],
    "full_peak_epoch": full_spike_ep,
    "mechanism": "no-film去除FiLM工况条件化调制,检测头仅重构无工况自适应;DS08c工况变化下no-film优化轨迹稳定性弱于full。head_clip=False(检测头不裁剪)允许头内部前向/梯度溢出(与DS04复核同型机制)。full臂虽瞬态峰值更高(11768)但FiLM条件化+优化恢复使其收敛;no-film臂ep68峰值356后ep69即nan未能恢复。KL曲线no臂末段688–918后nan,提示变分采样/exp(lv)数值溢出可能参与(与DS04复核lv无显式上下界一致)。",
    "confounds": "no-film与full同时差FiLM条件化;head不裁剪为两臂共同设置(非no-film独有);不能单独归因no-film,但同种子full收敛/no发散表明no-film臂在该数据/种子下稳定性不足。ep69为检测到非有限轮次,首个异常批次可能更早(每轮末检查,与DS04复核同限制)。",
    "disposition": "真实发散保留FAILED.json+outer_exit(code3另存,不覆盖曲线);不补零/不换种子/不重跑;t32暂停待Codex正式范围+no42审计通过;no-film臂DS08c结论降级描述性(该种子发散)。"
}
json.dump(audit, open(os.path.join(OUT, "t32_ds08c_no42_audit.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("no_s42: status", audit["status"], "ep", audit["diverged_epoch"], "loss_peak", audit["loss_curve_stats"]["max_finite"], "kl_nan", audit["kl_curve_stats"]["n_nan"])
print("full_s42: converged", audit["full_s42_comparison"]["converged"], "loss_peak", audit["full_s42_comparison"]["loss_curve_stats"]["max_finite"], "comp5", audit["full_s42_comparison"]["composite5"])
print("outer_exit", audit["outer_exit"]["outer_exit_code"], "no_raw_scores", not audit["per_window_keys"]["no_s42_raw_scores_exists"])
print("strict_hash(full)", audit["full_s42_comparison"]["strict_stats_sha256"][:16])
print("DONE")