# -*- coding: utf-8 -*-
"""④T19 CODEX_RELEASED范围放行拒绝自检（拒绝路径,exit2前于训练）：
无放行/非JSON/错task/seed不在范围/variant-arm错配 均拒。"""
import os, sys, json, subprocess, tempfile
PY = "/root/miniconda3/bin/python"
R = "/root/autodl-tmp/code/scripts/three_state_c0/t19_runner.py"
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src")
def run(td, variant="HPTLPT", arm="full", seed=123):
    r = subprocess.run([PY, R, "--variant", variant, "--arm", arm, "--seed", str(seed),
                        "--gpu", "0", "--out-dir", td, "--ep", "1"], env=env, capture_output=True, text=True, timeout=60)
    return r.returncode, (r.stdout + r.stderr).strip()[-120:]
results = []
# 1 无放行
td = tempfile.mkdtemp(); rc, out = run(td); results.append(("no_release_reject_exit2", rc == 2, out))
# 2 非JSON放行
td = tempfile.mkdtemp(); open(f"{td}/CODEX_RELEASED", "w").write("released plain text")
rc, out = run(td); results.append(("nonjson_release_reject_exit2", rc == 2, out))
# 3 错task
td = tempfile.mkdtemp(); json.dump({"task": "t21", "seeds": [123], "variants": ["HPTLPT"], "arms": ["full"]}, open(f"{td}/CODEX_RELEASED", "w"))
rc, out = run(td); results.append(("wrong_task_reject_exit2", rc == 2, out))
# 4 seed不在范围
td = tempfile.mkdtemp(); json.dump({"task": "t19", "seeds": [42], "variants": ["HPTLPT"], "arms": ["full"]}, open(f"{td}/CODEX_RELEASED", "w"))
rc, out = run(td); results.append(("seed_out_of_scope_reject_exit2", rc == 2, out))
# 5 variant错配
td = tempfile.mkdtemp(); json.dump({"task": "t19", "seeds": [123], "variants": ["HPTLPT"], "arms": ["full"]}, open(f"{td}/CODEX_RELEASED", "w"))
rc, out = run(td, variant="HPC"); results.append(("variant_mismatch_reject_exit2", rc == 2, out))
# 6 arm错配
td = tempfile.mkdtemp(); json.dump({"task": "t19", "seeds": [123], "variants": ["HPTLPT"], "arms": ["full"]}, open(f"{td}/CODEX_RELEASED", "w"))
rc, out = run(td, arm="no"); results.append(("arm_mismatch_reject_exit2", rc == 2, out))
allok = True
for name, ok, out in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {out[:90]}")
    allok = allok and ok
print("T19_RELEASE_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
