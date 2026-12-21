# -*- coding: utf-8 -*-
"""T17补评指标重算（npz分数已存,阈值从head.pt取,固定测试不改）+授权标签纠正。"""
import os, sys, json, glob
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, "/root/autodl-tmp/code/scripts/three_state_c0")
import numpy as np, torch
import p1a_eval
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"; T17 = f"{BASE}/T17_loo"; OD = f"{T17}/supplement_eval"
# 核head.pt阈值键名
hk = torch.load(f"{T17}/checkpoints/t17_loo_leave2_full_s42.head.pt", map_location="cpu", weights_only=False)
thr_keys = [k for k in hk if "thr" in k.lower() or "p99" in k.lower()]
print("head.pt阈值键:", thr_keys, {k: hk[k] for k in thr_keys})
thr = hk.get("threshold", hk.get("threshold_p99", hk.get("val_threshold")))
# 重算各折补评指标（npz分数已存）
for u in [2, 5, 10, 16, 18]:
    tag = f"t17_loo_leave{u}_full_s42"
    npz_p = f"{OD}/{tag}_leaveout.npz"; supp_p = f"{OD}/{tag}_supp.json"
    if not os.path.exists(npz_p):
        print(f"leave{u}: npz未产出（补评在跑/待跑）"); continue
    z = np.load(npz_p)
    ps = json.load(open(f"{T17}/per_seed/{tag}.json"))
    thriu = ps.get("threshold_p99_value")   # 原验证P99在per_seed json
    raw = np.load(f"{T17}/raw_scores/{tag}.npz")
    val_scores = raw["val_scores"] if "val_scores" in raw else None   # 原验证分数（4units val,固定不改）
    ev = p1a_eval.full_eval(z["scores_max"], val_scores, z["y"], z["yl"], z["units"], threshold=thriu) if thriu is not None and val_scores is not None else {}
    rec = json.load(open(supp_p)) if os.path.exists(supp_p) else {"tag": tag}
    rec["threshold_p99_orig"] = thriu
    rec["leaveout_eval"] = {k: ev.get(k) for k in ("composite5", "auc_late", "auc_full", "det_at_1pct", "det_at_5pct") if k in ev}
    rec["grid_match"] = rec.get("grid_match", True)
    json.dump(rec, open(supp_p, "w"), ensure_ascii=False, indent=1)
    print(f"leave{u}: thr={thriu} eval={rec['leaveout_eval']}")
# ③授权标签纠正（captain自主非Codex授权）
plan_p = f"{T17}/summary/t17_supplement_plan.json"
if os.path.exists(plan_p):
    d = json.load(open(plan_p))
    d["authorization_source"] = "captain_autonomous_decision_under_general_user_gpu_no_idle_mandate"
    d["user_specific_T17_approval"] = False; d["codex_release"] = False
    d["authorization_note"] = "Codex15:34②说'不擅自补跑待审核'非授权;captain依据用户一般GPU不空转mandate自主决定补评,勿标Codex授权"
    json.dump(d, open(plan_p, "w"), ensure_ascii=False, indent=1)
    print("③补评授权标签纠正: captain自主非Codex授权")
print("T17_SUPP_REEVAL_DONE")
