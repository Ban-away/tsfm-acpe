# -*- coding: utf-8 -*-
"""verify_first42真实NPZ自检（Codex要求非b'fake'）：用T18真实per_seed/config/npz。
成功路径+失败路径(config_hash错配/FAILED冲突/重复tag/缺npz/非有限scores/窗数错配)。"""
import os, sys, json, shutil, hashlib, subprocess, tempfile
import numpy as np
PY = "/root/miniconda3/bin/python"
VF = "/root/autodl-tmp/code/scripts/three_state_c0/verify_first42.py"
T18 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise"
TAG = "t18_interp_full_s42"
real_cfg = f"{T18}/configs/{TAG}.json"
real_ps = f"{T18}/per_seed/{TAG}.json"
real_npz = json.load(open(real_ps))["raw_score_path"]
cfg = json.load(open(real_cfg))
z = np.load(real_npz); n = int(z["scores"].size)
ch = hashlib.sha256(open(real_cfg, "rb").read()).hexdigest()
ph = hashlib.sha256(json.dumps([cfg.get("train_units"), cfg.get("test_units")]).encode()).hexdigest()

def setup(td):
    os.makedirs(f"{td}/configs", exist_ok=True); os.makedirs(f"{td}/per_seed", exist_ok=True)
    shutil.copy(real_cfg, f"{td}/configs/{TAG}.json")
    ps = json.load(open(real_ps)); ps["raw_score_path"] = real_npz; ps["test_windows"] = n
    json.dump(ps, open(f"{td}/per_seed/{TAG}.json", "w"))
    item = {"tag": TAG, "config_hash": ch, "partition_hash": ph,
            "train_units": cfg.get("train_units"), "test_units": cfg.get("test_units"),
            "n_windows": n, "status": "converged"}
    return item

def run_verify(td):
    r = subprocess.run([PY, VF, td], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()[-150:]

results = []
# 1 成功路径（真实NPZ）
td = tempfile.mkdtemp(); item = setup(td)
json.dump({"tags": [TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("success_real_npz_exit0", rc == 0, out))
# 2 config_hash错配
td = tempfile.mkdtemp(); item = setup(td); item["config_hash"] = "wrong"
json.dump({"tags": [TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("config_hash_mismatch_exit1", rc == 1, out))
# 3 FAILED冲突
td = tempfile.mkdtemp(); item = setup(td)
json.dump({"tags": [TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
json.dump({"status": "diverged"}, open(f"{td}/per_seed/{TAG}.FAILED.json", "w"))
rc, out = run_verify(td); results.append(("FAILED_conflict_exit1", rc == 1, out))
# 4 重复tag
td = tempfile.mkdtemp(); item = setup(td)
json.dump({"tags": [TAG, TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("duplicate_tag_exit1", rc == 1, out))
# 5 缺npz
td = tempfile.mkdtemp(); item = setup(td)
ps = json.load(open(f"{td}/per_seed/{TAG}.json")); ps["raw_score_path"] = "/nonexistent.npz"
json.dump(ps, open(f"{td}/per_seed/{TAG}.json", "w"))
json.dump({"tags": [TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("missing_npz_exit1", rc == 1, out))
# 6 非有限scores（临时npz含nan）
td = tempfile.mkdtemp(); item = setup(td)
bad = f"{td}/bad.npz"
np.savez(bad, scores=np.array([np.nan] * n), units=z["units"], wt=z["wt"], y=z["y"], yl=z["yl"], val_scores=z["val_scores"])
ps = json.load(open(f"{td}/per_seed/{TAG}.json")); ps["raw_score_path"] = bad
json.dump(ps, open(f"{td}/per_seed/{TAG}.json", "w"))
json.dump({"tags": [TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("nonfinite_scores_exit1", rc == 1, out))
# 7 窗数错配（清单n_windows!=实际NPZ）
td = tempfile.mkdtemp(); item = setup(td); item["n_windows"] = n + 1
json.dump({"tags": [TAG], "items": {TAG: item}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("n_windows_mismatch_exit1", rc == 1, out))
# 8 空清单
td = tempfile.mkdtemp()
json.dump({"tags": [], "items": {}}, open(f"{td}/first42_expected.json", "w"))
rc, out = run_verify(td); results.append(("empty_manifest_exit1", rc == 1 and "EMPTY_MANIFEST" in out, out))

allok = True
for name, ok, out in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {out[:100]}")
    allok = allok and ok
print("VERIFY_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL", f"(real NPZ n={n})")
sys.exit(0 if allok else 1)
