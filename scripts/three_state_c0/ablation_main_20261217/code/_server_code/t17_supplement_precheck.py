# -*- coding: utf-8 -*-
"""Codex15:34 T17补评方案CPU预检（无需重训,不动在训不新开GPU）+归档试载验证。
②现有T17仅评价减少训练机组对固定测试[11,14,15,20]影响,非留出机表现。补评：用原权重/原训练统计/原验证P99,
开发集留出机独立取整轨迹(核真实hs起点+同航班窗),留出机2/5/10/16/18窗数应14144/17134/15796/12691/14774。
①归档T17 checkpoints试载encoder170键/head10键+SHA256+大小。"""
import os, sys, json, glob, hashlib
sys.path.insert(0, "/root/autodl-tmp/code/src")
import numpy as np
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
T17 = f"{BASE}/T17_loo"; W = 60; STR = 60
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"})
ad = get_adapter(cfg)
EXPECT = {2: 14144, 5: 17134, 10: 15796, 16: 12691, 18: 14774}
def nc(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
print("=== ②留出机整轨迹窗数CPU预检（noncross同航班,含退化）===")
precheck = {}
for u in [2, 5, 10, 16, 18]:
    ud = ad.load_unit(u); X, cyc = ud["X"], ud["cyc"]
    hs = ud.get("hs"); z = np.flatnonzero(hs == 0) if hs is not None else None
    t_s = int(z[0]) if z is not None and len(z) else None
    wt_all = [t for t in range(W - 1, len(X) - 1, STR)]
    wt_nc = [t for t in wt_all if nc(cyc, t)]
    match = len(wt_nc) == EXPECT[u]
    precheck[f"leave{u}"] = {"unit": u, "total_rows": int(len(X)), "grid_windows": len(wt_all), "noncross_windows": len(wt_nc),
                           "expected": EXPECT[u], "match": match, "hs_onset_row": t_s}
    print(f"  leave{u}: 整轨迹noncross窗={len(wt_nc)} 期望{EXPECT[u]} match={match} hs起点行={t_s} 总行{len(X)}")
json.dump(precheck, open(f"{T17}/summary/t17_supplement_precheck.json", "w"), ensure_ascii=False, indent=1)
# ①归档T17 checkpoints试载
print("=== ①T17 checkpoints试载+SHA256+大小 ===")
import torch
ck = {}
for f in sorted(glob.glob(f"{T17}/checkpoints/*.pt")):
    bn = os.path.basename(f); sz = os.path.getsize(f)
    sha = hashlib.sha256(open(f, "rb").read()).hexdigest()
    try:
        d = torch.load(f, map_location="cpu", weights_only=False)
        if "encoder" in bn:
            nkeys = len(d) if isinstance(d, dict) else len(d.state_dict()) if hasattr(d, "state_dict") else "?"
        elif "head" in bn:
            nkeys = len(d.get("head", d)) if isinstance(d, dict) else "?"
        else:
            nkeys = "?"
        load_ok = True
    except Exception as e:
        nkeys = f"LOAD_FAIL:{e}"; load_ok = False
    ck[bn] = {"size": sz, "sha256": sha[:16], "keys": nkeys, "load_ok": load_ok}
    print(f"  {bn}: size={sz} sha={sha[:16]} keys={nkeys} load_ok={load_ok}")
json.dump(ck, open(f"{T17}/summary/t17_checkpoint_load_verify.json", "w"), ensure_ascii=False, indent=1)
print(f"checkpoints共{len(ck)}件（8组encoder+head=16期望）")
# 补评方案文档
plan = {"issue": "现有T17只替换tu训练机组TEST固定[11,14,15,20],p0_ncm:183只循环TEST→仅评价减少一台训练机组对固定测试影响,不能当留出机表现",
        "supplement_plan_no_retrain": "用fold原权重(encoder+head,trained on 4 units exclude fold)+原训练统计(mx/sx/mw/sw)+原验证P99,对留出机fold unit独立取整轨迹(全窗含退化,noncross同航班,核真实hs起点)评分sq→scores_max,用原P99阈值评价留出机退化检测;固定测试分数不改",
        "leaveout_windows_expected": EXPECT, "cpu_precheck": "t17_supplement_precheck.json",
        "status": "方案+CPU预检交Codex审核,不擅自补跑,不动在训不新开GPU不改协议",
        "isolation": "现有T17固定测试结果保留(仅减少训练机组影响),留出机补评待审核"}
json.dump(plan, open(f"{T17}/summary/t17_supplement_plan.json", "w"), ensure_ascii=False, indent=1)
print("T17_SUPPLEMENT_PRECHECK_DONE")
