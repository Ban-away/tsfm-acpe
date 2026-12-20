# -*- coding: utf-8 -*-
# 方案A+FDI 重启无损接续 v2：GPU池分配(杜绝同卡碰撞)，跳过已有JSON，NGPU并行。
import os, subprocess, queue
from concurrent.futures import ThreadPoolExecutor

RES = "/root/autodl-tmp/code/runs/full_validation"
NCM = "/root/autodl-tmp/scripts/p0_ncm.py"
FD = "/root/autodl-tmp/scripts/p0_fdi.py"
PY = "/root/miniconda3/bin/python"
NGPU = int(os.environ.get("NGPU", "3"))
Q = "/root/autodl-tmp/logs_results/program_queue.log"

tasks = []
for ds in ["DS04", "DS07"]:
    for s in [42, 123, 456, 789, 2024]:
        for arm, extra in [("A", ["--no-film"]), ("D", [])]:
            tag = f"ncm_{ds}_{arm}_s{s}"
            if not os.path.exists(f"{RES}/p0_unified_{tag}.json"):
                tasks.append((NCM, ["--dataset", ds, "--exp", "finetune", "--seed", str(s), "--tag", tag, "--head-clip"] + extra, tag))
for s in [42, 123, 456, 789, 2024]:
    for arm, extra in [("A", ["--no-film"]), ("D", [])]:
        tag = f"fdDS04_{arm}_s{s}"
        if not os.path.exists(f"{RES}/p0_unified_{tag}.json"):
            tasks.append((FD, ["--exp", "finetune", "--seed", str(s), "--tag", tag, "--head-clip"] + extra, tag))

gpu_pool = queue.Queue()
for g in range(NGPU):
    gpu_pool.put(g)

with open(Q, "a") as f:
    f.write(f"[resume3] NGPU={NGPU} pending={len(tasks)} (gpu-pool v2)\n")
print("pending", len(tasks), flush=True)

def run(item):
    script, args, tag = item
    gpu = gpu_pool.get()
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH="/root/autodl-tmp/code/src",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(Q, "a") as f:
            f.write(f"[resume3] {tag} start gpu{gpu}\n")
        with open(f"/root/autodl-tmp/logs_results/resume3_{tag}.log", "w") as log:
            rc = subprocess.call([PY, script] + args, env=env, stdout=log, stderr=log)
        with open(Q, "a") as f:
            f.write(f"[resume3] {tag} exit={rc}\n")
        print(tag, "exit", rc, flush=True)
    finally:
        gpu_pool.put(gpu)

with ThreadPoolExecutor(max_workers=NGPU) as ex:
    list(ex.map(run, tasks))

with open(Q, "a") as f:
    f.write("[resume3] ALL DONE\n")
print("ALL DONE", flush=True)
