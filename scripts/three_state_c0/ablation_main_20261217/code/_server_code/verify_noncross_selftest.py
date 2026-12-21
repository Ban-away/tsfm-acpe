# -*- coding: utf-8 -*-
"""verify_noncross自检：固定9项缺失/失败/数不符/串门/错版拒绝路径+全成功路径。"""
import os, sys, json, subprocess, tempfile, shutil
import numpy as np
PY = "/root/miniconda3/bin/python"
VF = "/root/autodl-tmp/code/scripts/three_state_c0/verify_noncross.py"
TAGS = ["nc_DS04_full_s42", "nc_DS04_no_s42", "nc_DS07_full_s42", "nc_DS07_no_s42",
        "nc_DS02_full_s42", "nc_DS02_no_s42", "nc_DS02_cnnae_s42", "t19_HPTLPT_full_s42", "t19_HPTLPT_no_s42"]
COUNTS = {"nc_DS04_full_s42": (2089, 520, 59697), "nc_DS04_no_s42": (2089, 520, 59697),
          "nc_DS07_full_s42": (1594, 398, 47484), "nc_DS07_no_s42": (1594, 398, 47484),
          "nc_DS02_full_s42": (1710, 427, 33428), "nc_DS02_no_s42": (1710, 427, 33428),
          "nc_DS02_cnnae_s42": (1710, 427, 33428)}
def make_entry(td, tag, n=100, test_units=None, commit="abc123", train_windows=None):
    os.makedirs(f"{td}/configs", exist_ok=True); os.makedirs(f"{td}/per_seed", exist_ok=True); os.makedirs(f"{td}/raw_scores", exist_ok=True)
    tu = test_units or [11, 14, 15, 20]
    npzp = f"{td}/raw_scores/{tag}.npz"
    np.savez(npzp, scores=np.random.rand(n), units=np.array([tu[0]] * n), wt=np.arange(n),
             y=np.zeros(n, int), yl=np.zeros(n, int), val_scores=np.random.rand(20))
    cfg = {"commit": commit, "test_units": tu, "train_units": [2, 5, 10, 16, 18],
           "train_windows": train_windows if train_windows is not None else (COUNTS.get(tag, (1702, 424, n))[0]),
           "val_windows": COUNTS.get(tag, (1702, 424, n))[1],
           "downsample_protocol": {"key_check": {"no_cross_partition_move": True}}}
    json.dump(cfg, open(f"{td}/configs/{tag}.json", "w"))
    ps = {"converged": True, "raw_score_path": npzp, "composite5": 0.9}
    json.dump(ps, open(f"{td}/per_seed/{tag}.json", "w"))
def run(td):
    r = subprocess.run([PY, VF, td], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()[-150:]
results = []
# 1 全缺失
td = tempfile.mkdtemp(); rc, out = run(td); results.append(("all_missing_exit1", rc == 1, out))
# 2 全成功（9项fabricated,DS04/07/DS02用核定train/val,test用n=100须匹配核定test→不符;故success仅T19+数匹配项）
# 为成功路径,DS04/07/DS02的test须==核定test数;fabricate n=核定test
td = tempfile.mkdtemp()
for tag in TAGS:
    if tag in COUNTS:
        make_entry(td, tag, n=COUNTS[tag][2], train_windows=COUNTS[tag][0])
    else:
        make_entry(td, tag, n=100)
rc, out = run(td); results.append(("all_9_success_exit0", rc == 0, out))
# 3 FAILED冲突
td = tempfile.mkdtemp()
for tag in TAGS:
    make_entry(td, tag, n=COUNTS[tag][2] if tag in COUNTS else 100, train_windows=COUNTS.get(tag, (1702,))[0])
json.dump({"status": "failed"}, open(f"{td}/per_seed/nc_DS04_full_s42.FAILED.json", "w"))
rc, out = run(td); results.append(("failed_conflict_exit1", rc == 1, out))
# 4 数不符
td = tempfile.mkdtemp()
for tag in TAGS:
    make_entry(td, tag, n=COUNTS[tag][2] if tag in COUNTS else 100, train_windows=COUNTS.get(tag, (1702,))[0])
cfg = json.load(open(f"{td}/configs/nc_DS04_full_s42.json")); cfg["train_windows"] = 9999
json.dump(cfg, open(f"{td}/configs/nc_DS04_full_s42.json", "w"))
rc, out = run(td); results.append(("count_mismatch_exit1", rc == 1, out))
# 5 串门（NPZ机组越出config官方test分区,config保持官方）
td = tempfile.mkdtemp()
for tag in TAGS:
    make_entry(td, tag, n=COUNTS[tag][2] if tag in COUNTS else 100, train_windows=COUNTS.get(tag, (1702,))[0])
# 重写nc_DS04_full NPZ机组为99（越出config test_units[11,14,15,20]）
npzp = f"{td}/raw_scores/nc_DS04_full_s42.npz"; z = np.load(npzp)
np.savez(npzp, scores=z["scores"], units=np.full(len(z["scores"]), 99), wt=z["wt"], y=z["y"], yl=z["yl"], val_scores=z["val_scores"])
rc, out = run(td); results.append(("cross_talk_exit1", rc == 1, out))
# 6 错版（无commit）
td = tempfile.mkdtemp()
for tag in TAGS:
    make_entry(td, tag, n=COUNTS[tag][2] if tag in COUNTS else 100, train_windows=COUNTS.get(tag, (1702,))[0])
cfg = json.load(open(f"{td}/configs/nc_DS04_full_s42.json")); cfg.pop("commit")
json.dump(cfg, open(f"{td}/configs/nc_DS04_full_s42.json", "w"))
rc, out = run(td); results.append(("no_version_exit1", rc == 1, out))
allok = True
for name, ok, out in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {out[:100]}")
    allok = allok and ok
print("VERIFY_NONCROSS_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
