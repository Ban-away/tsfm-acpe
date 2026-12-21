# -*- coding: utf-8 -*-
import os, json, subprocess, glob
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
R3 = f"{BASE}/T21_noncross_round3_DS02"
print("=== round3 per_seed真实终态 ===")
for f in sorted(glob.glob(f"{R3}/per_seed/*.json")):
    bn = os.path.basename(f)
    if "p1a_eval" in bn:
        continue
    d = json.load(open(f))
    print(f"  {bn}: status={d.get('status')} converged={d.get('converged')} reason={d.get('reason','')} ep={d.get('diverged_epoch','')}")
print("=== 隔离区 ===")
q = f"{BASE}/_quarantine_false_monitor_20261220"
if os.path.isdir(q):
    print("  ", os.listdir(q))
print("=== 在训p0_ncm --tag进程（真实训练）===")
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
for l in ps.split("\n"):
    if "p0_ncm.py" in l and "--tag" in l and "grep" not in l:
        parts = l.split()
        tag = parts[parts.index("--tag") + 1] if "--tag" in parts else "?"
        gpu = parts[parts.index("--gpu") + 1] if "--gpu" in parts else "?"
        print(f"  PID={parts[1]} tag={tag} gpu={gpu}")
print("=== full_s123日志尾（确认在训非失败）===")
lg = f"{R3}/logs/sched_nc_DS02_full_s123.log"
if os.path.exists(lg):
    print("  ", open(lg, errors="replace").read()[-200:].replace("\n", " "))
print("=== no-film各种子终态/发散 ===")
for s in [123, 456, 789, 2024]:
    fp = f"{R3}/per_seed/nc_DS02_no_s{s}.FAILED.json"; pp = f"{R3}/per_seed/nc_DS02_no_s{s}.json"
    if os.path.exists(fp):
        d = json.load(open(fp)); print(f"  no_s{s}: FAILED ep={d.get('diverged_epoch')} reason={d.get('reason','diverged')}")
    elif os.path.exists(pp):
        d = json.load(open(pp)); print(f"  no_s{s}: converged={d.get('converged')}")
    else:
        print(f"  no_s{s}: 无终态(在训/待跑)")
print("=== 监控47717已停确认 ===")
print("  47717 alive:", any("t21_manual_boundary_monitor" in l and "grep" not in l for l in ps.split("\n")))
print("=== GPU ===")
print(subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout)
print("DIAG_ROUND3_DONE")
