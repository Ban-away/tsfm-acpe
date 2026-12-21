# -*- coding: utf-8 -*-
import os, json, subprocess
B = "/root/autodl-tmp/code/runs/ablation_main_20261217"
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
print("=== 调度器59866存活 ===")
for l in ps.split("\n"):
    if "t21_unified_scheduler.py" in l and "grep" not in l and "_fix" not in l:
        print("  PID", l.split()[1])
print("=== GPU ===")
print(subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout)
print("=== 在训p0_ncm --tag ===")
for l in ps.split("\n"):
    if "p0_ncm.py" in l and "--tag" in l and "grep" not in l:
        p = l.split(); tag = p[p.index("--tag") + 1]; gpu = p[p.index("--gpu") + 1] if "--gpu" in p else "?"
        print(f"  PID={p[1]} tag={tag} gpu={gpu}")
print("=== unified log尾 ===")
print(open(f"{B}/unified_scheduler.log", errors="replace").read()[-500:])
print("=== round2 GPU1对应DS04 no 4项终态 ===")
R2 = f"{B}/T21_noncross_round2"
for s in [123, 456, 789, 2024]:
    t = f"nc_DS04_no_s{s}"
    ok = os.path.exists(f"{R2}/per_seed/{t}.json") or os.path.exists(f"{R2}/per_seed/{t}.FAILED.json")
    print(f"  {t}: terminal={ok}")
print("=== round3 cnnae_s789依赖full_s789 ===")
R3 = f"{B}/T21_noncross_round3_DS02"
for t in ["nc_DS02_full_s789", "nc_DS02_no_s789", "nc_DS02_cnnae_s789"]:
    pp = f"{R3}/per_seed/{t}.json"; fp = f"{R3}/per_seed/{t}.FAILED.json"
    print(f"  {t}: per_seed={os.path.exists(pp)} FAILED={os.path.exists(fp)}")
print("DIAG_GPU1_DONE")
