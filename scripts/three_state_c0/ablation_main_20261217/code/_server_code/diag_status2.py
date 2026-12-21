# -*- coding: utf-8 -*-
import hashlib, os, json, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R1 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
print("p0_ncm SHA=", hashlib.sha256(open(f"{S}/p0_ncm.py","rb").read()).hexdigest())
print("p1a_cnnae SHA=", hashlib.sha256(open(f"{S}/p1a_cnnae.py","rb").read()).hexdigest())
print("HEAD=", subprocess.run(["git","-C","/root/autodl-tmp/code","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip())
mv = f"{R1}/summary/manual_verify_result.json"
if os.path.exists(mv):
    d = json.load(open(mv)); print("round1 verify_noncross_exit=", d.get("verify_noncross_exit"))
    print(d.get("verify_output","")[:300])
else:
    print("round1 manual_verify_result not yet")
print("--- gpu ---")
print(subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True).stdout)
print("--- running runners ---")
out = subprocess.run(["ps","aux"],capture_output=True,text=True).stdout
for line in out.split("\n"):
    if ("t21_noncross_runner" in line or "t19_runner" in line or "p1a_cnnae" in line) and "grep" not in line:
        print(" ", " ".join(line.split()[10:18]))
