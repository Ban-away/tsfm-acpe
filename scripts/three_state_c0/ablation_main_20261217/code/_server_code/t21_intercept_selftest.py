# -*- coding: utf-8 -*-
"""③T21放行前拦截自检：错版本/错分区在启动训练前被拒（exit非0+无per_seed/config产出）。"""
import os, sys, json, subprocess, tempfile
PY = "/root/miniconda3/bin/python"
R = "/root/autodl-tmp/code/scripts/three_state_c0/t21_runner.py"
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src")
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
def run(td, sc):
    if sc is not None:
        json.dump(sc, open(f"{td}/CODEX_RELEASED", "w"))
    r = subprocess.run([PY, R, "--seed", "123", "--datasets", "DS04", "--arm", "full",
                        "--gpu", "0", "--no-manifest-reset", "--out-dir", td], env=env, capture_output=True, text=True, timeout=90)
    produced = os.path.exists(f"{td}/per_seed/t21_DS04_full_s123.json") or os.path.exists(f"{td}/configs/t21_DS04_full_s123.json")
    return r.returncode, produced, (r.stdout + r.stderr).strip()[-100:]
results = []
# 1 错版本（启动前拒,无训练产出）
td = tempfile.mkdtemp()
rc, prod, out = run(td, {"task": "t21", "seeds": [123], "datasets": ["DS04"], "arms": ["full"], "version": "wrong_version"})
results.append(("wrong_version_intercepted_before_train", rc != 0 and not prod, out))
# 2 错分区（启动前拒）
td = tempfile.mkdtemp()
rc, prod, out = run(td, {"task": "t21", "seeds": [123], "datasets": ["DS04"], "arms": ["full"],
                         "version": commit, "partition_hash": {"DS04": "wrong_partition"}})
results.append(("wrong_partition_intercepted_before_train", rc != 0 and not prod, out))
# 3 无放行（seed123拒）
td = tempfile.mkdtemp()
rc, prod, out = run(td, None)
results.append(("no_release_reject", rc == 2 and not prod, out))
# 4 错task
td = tempfile.mkdtemp()
rc, prod, out = run(td, {"task": "t19", "seeds": [123], "datasets": ["DS04"], "arms": ["full"]})
results.append(("wrong_task_reject", rc == 2 and not prod, out))
allok = True
for name, ok, out in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {out[:90]}")
    allok = allok and ok
print("T21_INTERCEPT_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
