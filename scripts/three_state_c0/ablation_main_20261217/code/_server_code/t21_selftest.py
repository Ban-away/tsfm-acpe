# -*- coding: utf-8 -*-
"""t21隔离自检（CPU，不动在训T18）：门控拒非42/未放行 + verify空清单/缺项/错配/合成成功路径。"""
import os, sys, json, subprocess, hashlib, shutil, tempfile
S = "/root/autodl-tmp/code/scripts/three_state_c0"
PY = "/root/miniconda3/bin/python"
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src")
results = []
def run(cmd):
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout.strip()[-200:]

# 1 拒非42
rc, out = run([PY, f"{S}/t21_runner.py", "--seed", "123", "--out-dir", "/tmp/t21_st1"])
results.append(("reject_non42_exit2", rc == 2, out))
# 2 未放行+AWAITING存在拒启
d = "/tmp/t21_st2"; os.makedirs(d, exist_ok=True)
open(f"{d}/AWAITING_CODEX_RELEASE", "w").write("awaiting")
rc, out = run([PY, f"{S}/t21_runner.py", "--seed", "42", "--out-dir", d])
results.append(("reject_awaiting_unreleased_exit2", rc == 2, out))
# 3 verify空清单
d = "/tmp/t21_st3"; os.makedirs(d, exist_ok=True)
rc, out = run([PY, f"{S}/verify_first42.py", d])
results.append(("verify_empty_manifest_exit1", rc == 1 and "EMPTY_MANIFEST" in out, out))
# 4 verify缺项（tags有但items缺）
d = "/tmp/t21_st4"; os.makedirs(d, exist_ok=True)
json.dump({"tags": ["t21_DS04_full_s42"], "items": {}}, open(f"{d}/first42_expected.json", "w"))
rc, out = run([PY, f"{S}/verify_first42.py", d])
results.append(("verify_missing_item_exit1", rc == 1, out))
# 5 verify合成成功路径（fake converged config/per_seed/npz对齐）
d = "/tmp/t21_st5"; os.makedirs(f"{d}/configs", exist_ok=True); os.makedirs(f"{d}/per_seed", exist_ok=True)
tag = "t21_DS04_full_s42"
cfg = {"train_units": [1,2,3,4,5,6], "test_units": [7,8,9,10], "train_windows": 100, "val_windows": 20,
       "strict_stats": {"stats_sha256": "abc"}}
json.dump(cfg, open(f"{d}/configs/{tag}.json", "w"))
ch = hashlib.sha256(open(f"{d}/configs/{tag}.json","rb").read()).hexdigest()
ph = hashlib.sha256(json.dumps([cfg["train_units"],cfg["test_units"]]).encode()).hexdigest()
npzp = f"{d}/per_seed/{tag}.npz"; open(npzp, "wb").write(b"fake")
ps = {"test_windows": 500, "converged": True, "raw_score_path": npzp, "p1a_eval": {"composite5": 0.9}}
json.dump(ps, open(f"{d}/per_seed/{tag}.json", "w"))
manifest = {"tags": [tag], "items": {tag: {"tag": tag, "status": "converged", "config_hash": ch,
            "partition_hash": ph, "train_units": cfg["train_units"], "test_units": cfg["test_units"],
            "n_windows": 500}}}
json.dump(manifest, open(f"{d}/first42_expected.json", "w"))
rc, out = run([PY, f"{S}/verify_first42.py", d])
results.append(("verify_synthetic_success_exit0_AWAITING", rc == 0 and os.path.exists(f"{d}/AWAITING_CODEX_RELEASE"), out))
# 6 verify错配（改config_hash）
manifest["items"][tag]["config_hash"] = "wrong"
json.dump(manifest, open(f"{d}/first42_expected.json", "w"))
os.remove(f"{d}/AWAITING_CODEX_RELEASE")
rc, out = run([PY, f"{S}/verify_first42.py", d])
results.append(("verify_mismatch_exit1_noAWAITING", rc == 1 and not os.path.exists(f"{d}/AWAITING_CODEX_RELEASE"), out))
# 7 CODEX_RELEASED空白不放行（seed123仍拒）
d = "/tmp/t21_st7"; os.makedirs(d, exist_ok=True); open(f"{d}/CODEX_RELEASED", "w").write("   ")
rc, out = run([PY, f"{S}/t21_runner.py", "--seed", "123", "--out-dir", d])
results.append(("blank_release_not_accepted_exit2", rc == 2, out))

allok = True
for name, ok, out in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {out[:120]}")
    allok = allok and ok
print("T21_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
