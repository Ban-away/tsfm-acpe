# -*- coding: utf-8 -*-
import os, subprocess, sys
B = r"方案与实验\实验结果\主配置消融_20261217\P1A_strict"
R = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict"
env = dict(os.environ, PYTHONIOENCODING="utf-8", SSHPASS="wijmdReHpwdx")
tags = [f"p1a_{a}_s{s}" for a in ["full", "no", "cnnae"] for s in [42, 123, 456, 789, 2024]]
tags += [f"p1a_{m}" for m in ["mad", "pca", "knn", "lof", "ols"]]
def get(rp, lp):
    if os.path.exists(lp) and os.path.getsize(lp) > 0:
        return True
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    r = subprocess.run([sys.executable, r"方案与实验\环境与配置\ssh_file.py", "get", rp, lp],
                       env=env, capture_output=True, encoding="utf-8", errors="replace")
    return r.returncode == 0
n_ok = n_fail = 0
for t in tags:
    is_failed = get(f"{R}/per_seed/{t}.FAILED.json", os.path.join(B, "per_seed", t + ".FAILED.json"))
    if is_failed:
        files = [("logs", t + ".log")]
    else:
        files = [("per_seed", t + ".json"), ("per_seed", t + ".p1a_eval.json"),
                 ("configs", t + ".json"), ("logs", t + ".log"), ("raw_scores", t + ".npz")]
    for sub, fn in files:
        if get(f"{R}/{sub}/{fn}", os.path.join(B, sub, fn)):
            n_ok += 1
        else:
            n_fail += 1
print(f"P1A lightweight sweep: ok={n_ok} fail={n_fail}")
