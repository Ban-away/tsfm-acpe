# -*- coding: utf-8 -*-
"""T17 LOO setup+许可+15项清单+CPU预检（留一划分/统计排除留出机/样本数/逐窗键）。"""
import os, sys, json, hashlib, time, subprocess
sys.path.insert(0, "/root/autodl-tmp/code/src")
import numpy as np
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
S = "/root/autodl-tmp/code/scripts/three_state_c0"
T17 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"; P0 = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
print("HEAD match=", head == VER, "p0 match=", p0 == P0)
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{T17}/{sub}", exist_ok=True)
ALL = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]; SEEDS = [42, 123, 456]; W = 60; STR = 60; N_W = 4
rel = {"task": "t17_loo", "dataset": "DS02", "arm": "full", "seeds": SEEDS, "folds_leave_unit": ALL,
       "version": VER, "p0_ncm_sha256": P0, "released_by": "user permanent mandate GPU不空转自主决策储备", "released_at": time.strftime("%F %T"),
       "protocol": "DS02训练[2,5,10,16,18]每次留1台5折,full×3种子=15;统计与P99排除留出机;测试[11,14,15,20]单列;noncross-flight+strict-stats+p1a300轮;锁HEAD/p0SHA"}
json.dump(rel, open(f"{T17}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
tags = [f"t17_loo_leave{u}_full_s{s}" for u in ALL for s in SEEDS]
json.dump({"tags": tags, "folds": ALL, "seeds": SEEDS, "arm": "full", "n_items": 15, "frozen_at": time.strftime("%F %T")},
          open(f"{T17}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
# CPU预检：LOO划分样本数+统计排除留出机
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"})
ad = get_adapter(cfg)
def nc(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
precheck = {}
for fold in ALL:
    tu = [u for u in ALL if u != fold]; tr_n = 0; va_n = 0; tr_units = []
    for u in tu:
        ud = ad.load_unit(u); X, cyc = ud["X"], ud["cyc"]
        uw = [t for t in window_ends(X.shape[0], W, 1, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
        nv = max(1, int(len(uw) * 0.2))
        va = [t for t in uw[:nv] if nc(cyc, t)]; tr = [t for t in uw[nv:] if nc(cyc, t)]
        tr_n += len(tr); va_n += len(va); tr_units.append(u)
    test_n = 0
    for u in TEST:
        ud = ad.load_unit(u); X, cyc = ud["X"], ud["cyc"]
        test_n += sum(1 for t in window_ends(X.shape[0], W, 1, STR) if t >= W and nc(cyc, t))
    precheck[f"leave{fold}"] = {"train_units": tr_units, "leave_out": fold, "train_windows": tr_n, "val_windows": va_n, "test_windows": test_n,
                              "stats_exclude_leaveout": fold not in tr_units, "test_separate": TEST}
    print(f"leave{fold}: tu={tr_units} train={tr_n} val={va_n} test={test_n} 统计排除留出机={fold not in tr_units}")
json.dump(precheck, open(f"{T17}/summary/t17_loo_cpu_precheck.json", "w"), ensure_ascii=False, indent=1)
print("T17_SETUP_PRECHECK_DONE")
