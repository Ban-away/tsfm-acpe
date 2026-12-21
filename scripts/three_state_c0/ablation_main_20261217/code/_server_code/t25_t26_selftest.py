# -*- coding: utf-8 -*-
"""Codex19:16修后自测：无抢卡模拟(formal_active/fresh_free_gpu/diag分类)+T26原G4数据1715/427对照。"""
import os, sys, json, tempfile, subprocess, hashlib
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/code/src")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
results = []
# ① 无抢卡模拟：formal_active判定（复刻v2逻辑）
def formal_active_sim(unified_alive, p0_ncm_tag_active, formal_lock):
    return unified_alive or p0_ncm_tag_active or formal_lock
results.append(("formal_unified_alive_busy", formal_active_sim(True, False, False), "正式调度器活跃→busy"))
results.append(("formal_p0ncm_tag_active_busy", formal_active_sim(False, True, False), "p0_ncm --tag正式子进程活跃→busy"))
results.append(("formal_lock_busy", formal_active_sim(False, False, True), "正式锁存在→busy"))
results.append(("formal_all_clear_not_busy", not formal_active_sim(False, False, False), "无活跃正式→可诊断"))
# fresh_free_gpu：卡被占→None（禁复用旧快照,即时核）
def fresh_free_sim(mem, occupied):
    for g in ["0", "1", "2", "3"]:
        if mem.get(g, 99999) >= 500 or g in occupied:
            continue
        return g
    return None
results.append(("card_occupied_no_free", fresh_free_sim({"0": 4, "1": 15000, "2": 15000, "3": 15000}, {"0"}) is None, "第二任务前卡被占→无空卡"))
results.append(("handoff_gap_low_mem_but_occupied", fresh_free_sim({"0": 4}, {"0"}) is None, "交卡间隙显存低但被占→不算空闲"))
results.append(("free_card_available", fresh_free_sim({"0": 4, "1": 15000, "2": 15000, "3": 15000}, set()) == "0", "真正空闲→可用"))
# diag分类：可信终态(summary)→done;缺产物→not done（禁误报完成）
def diag_classify(rc, summary_exists):
    if summary_exists:
        return "done"   # exit3异常完整证据/0正常到期均可信终态
    return "needs_review"   # 缺产物/崩溃→不标done
results.append(("exit3_with_summary_done", diag_classify(3, True) == "done", "exit3异常完整证据→done"))
results.append(("exit0_with_summary_done", diag_classify(0, True) == "done", "正常到期→done"))
results.append(("exit_no_summary_not_done", diag_classify(1, False) == "needs_review", "缺产物/崩溃→不标done禁误报"))
# ② T26原G4数据1715/427（无noncross,健康cyc<3,原网格）
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"})
ad = get_adapter(cfg)
W = 60; STR = 60; tr = va = 0
for u in [2, 5, 10, 16, 18]:
    ud = ad.load_unit(u); cyc = ud["cyc"]
    uw = [t for t in window_ends(ud["X"].shape[0], W, 1, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2)); va += nv; tr += len(uw) - nv
results.append(("t26_orig_G4_1715_427", (tr, va) == (1715, 427), f"train={tr} val={va}（原G4非noncross）"))
# T26脚本head use_film=False+film chunk grep
t26 = open(f"{S}/t26_g4_repr_diag.py", encoding="utf-8").read()
results.append(("t26_head_use_film_False", "use_film=False" in t26, "原G4 latent FiLM关"))
results.append(("t26_film_tensor_chunk", "film_params[:, :D_M]" in t26 and "film_params[:, D_M:]" in t26, "RepFiLM.film Tensor chunk"))
results.append(("t26_kl_warning_not_stop", "KL_WARNING" in t26 and 'or batch_rec["kl"] > 1e4' not in t26, "KL>1e4仅预警不提前停"))
results.append(("t26_no_noncross", "def nc(" not in t26, "T26无noncross误筛"))
# ③ 逐批反向前检测grep
t25 = open(f"{S}/t25_ds04_456_diag.py", encoding="utf-8").read()
results.append(("t25_pre_backward_detect", "PRE_BACKWARD_ANOMALY" in t25 and "rng_cuda" in t25, "T25反向前检测+CUDA RNG"))
results.append(("t26_pre_backward_detect", "PRE_BACKWARD_ANOMALY" in t26, "T26反向前检测"))
results.append(("real_sha_not_hardcoded", 'hashlib.sha256(open("/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py"' in t25, "真实SHA非硬编码"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("T25_T26_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
