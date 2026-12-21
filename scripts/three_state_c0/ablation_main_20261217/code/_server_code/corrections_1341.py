# -*- coding: utf-8 -*-
"""Codex13:41增量纠正（仅CPU/证据,不动在训/排队,不重跑,保留原始证据）。"""
import os, json, glob, time
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
# ①T26批内尖峰纠正（原"复现ep1发散"过述→批内尖峰超阈值,与原判据ep末不同,非复现ep9非因果证明）
T26 = f"{BASE}/G4_repr_diag"
sp = f"{T26}/per_seed/diag_G4_repr_s42_diag_summary.json"
if os.path.exists(sp):
    d = json.load(open(sp))
    d["anomaly_type"] = "intra_batch_spike"
    d["anomaly_wording_correction"] = "批内尖峰intra_batch_spike：诊断脚本每批反向前判断,ep1 batch索引2(第3批)loss=14518066176 KL~1.45e13数值有限但超阈值;原p0_ncm:394每轮最后一批后判断(原G4 repr42 ep1末1018.51/ep9末2.15e23),判据位置不同(ep末vs批内);不能称复现第9轮发散或已证明因果,不重跑"
    d["not_reproduce_ep9_divergence"] = True
    d["not_causal_proof"] = True
    d["original_criterion_ep_end_vs_diag_intra_batch"] = True
    json.dump(d, open(sp, "w"), ensure_ascii=False, indent=1)
    print("①T26批内尖峰纠正: intra_batch_spike超阈值（非复现ep9发散非因果证明,原判据ep末不同）")
# ②T19恢复十份隔离scores_max_not_allclose_isolated（units/wt/y/yl一致但scores_max不allclose）
T19 = f"{BASE}/T19_unit_holdout/channel_recovery"
iso = 0
for f in glob.glob(f"{T19}/*_recovery.json"):
    d = json.load(open(f))
    if d.get("status") == "weights_missing":
        continue
    d["scores_max_isolation"] = "scores_max_not_allclose_isolated"
    d["scores_max_isolation_note"] = "10/10 units/wt/y/yl一致但scores_max与原始不allclose(RNG采样态未存),隔离勿作原分数;原结果及权重保留"
    d["units_wt_y_yl_consistent"] = True
    json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
    iso += 1
print(f"②T19恢复十份隔离scores_max_not_allclose_isolated共{iso}份（原结果权重保留）")
# ③T17授权来源纠正（captain依据用户一般GPU不空转mandate自主决定,非用户专项批准T17非Codex放行）
T17 = f"{BASE}/T17_loo"
ua = f"{T17}/USER_AUTHORIZED_RESERVE"
if os.path.exists(ua):
    d = json.load(open(ua))
    d["released_by"] = "captain依据用户一般GPU不空转mandate自主决定启动储备（非用户13:30专项批准T17,用户无T17专项原话;非Codex放行,Codex未签发）"
    d["authorization_source"] = "captain_autonomous_decision_under_general_user_gpu_no_idle_mandate"
    d["user_specific_T17_approval"] = False
    d["codex_release"] = False
    d["source_correction_note"] = "保留真实授权来源不虚构:用户一般mandate GPU不空转→captain自主决定T17储备,非专项批准非Codex签发"
    json.dump(d, open(ua, "w"), ensure_ascii=False, indent=1)
    print("③T17授权来源纠正: captain依据用户一般GPU不空转mandate自主决定（非专项批准非Codex放行,真实来源不虚构）")
print("CORRECTIONS_1341_DONE")
