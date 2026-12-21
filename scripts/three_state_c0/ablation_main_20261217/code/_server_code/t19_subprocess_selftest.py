# -*- coding: utf-8 -*-
"""③t19_runner subprocess晚import修复自测：非42带许可触发released()版本校验subprocess,无NameError。"""
import os, sys, json, subprocess, tempfile
PY = "/root/miniconda3/bin/python"
R = "/root/autodl-tmp/code/scripts/three_state_c0/t19_runner.py"
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src")
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
def run(td, sc, seed=123):
    if sc is not None:
        json.dump(sc, open(f"{td}/CODEX_RELEASED", "w"))
    r = subprocess.run([PY, R, "--variant", "HPTLPT", "--arm", "full", "--seed", str(seed), "--gpu", "0", "--out-dir", td, "--ep", "1"],
                       env=env, capture_output=True, text=True, timeout=90)
    return r.returncode, (r.stdout + r.stderr).strip()[-150:]
results = []
# 错版本许可→released()调subprocess版本校验,应拒exit2无NameError
td = tempfile.mkdtemp()
rc, out = run(td, {"task": "t19", "seeds": [123], "variants": ["HPTLPT"], "arms": ["full"], "version": "wrong"})
results.append(("wrong_version_no_NameError_reject", rc == 2 and "NameError" not in out, out))
# 正确版本+scope许可→released()True→进入数据加载(无NameError);ep1会训练但timeout前可能加载;检无NameError即可
td = tempfile.mkdtemp()
rc, out = run(td, {"task": "t19", "seeds": [123], "variants": ["HPTLPT"], "arms": ["full"], "version": commit})
results.append(("correct_version_no_NameError", "NameError" not in out, out))
allok = True
for name, ok, out in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {out[:100]}")
    allok = allok and ok
print("T19_SUBPROCESS_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
