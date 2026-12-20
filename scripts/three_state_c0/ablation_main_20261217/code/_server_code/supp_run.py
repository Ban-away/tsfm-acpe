# -*- coding: utf-8 -*-
# 补充实验:C0 noVAE配对消融×5 + 拼接臂对照×5。2卡GPU池。
import os, subprocess, queue
from concurrent.futures import ThreadPoolExecutor
RES = "/root/autodl-tmp/code/runs/full_validation"
NCM = "/root/autodl-tmp/scripts/p0_ncm.py"
PY = "/root/miniconda3/bin/python"
NGPU = 2
Q = "/root/autodl-tmp/logs_results/program_queue.log"
tasks = []
for s in [42, 123, 456, 789, 2024]:
    tag = f"nv_DS02_s{s}"
    if not os.path.exists(f"{RES}/p0_unified_{tag}.json"):
        tasks.append((["--dataset", "DS02", "--exp", "finetune", "--no-vae", "--head-clip", "--seed", str(s), "--tag", tag], tag))
for s in [42, 123, 456, 789, 2024]:
    tag = f"cc_DS02_s{s}"
    if not os.path.exists(f"{RES}/p0_unified_{tag}.json"):
        tasks.append((["--dataset", "DS02", "--exp", "finetune", "--concat", "--no-film", "--head-clip", "--seed", str(s), "--tag", tag], tag))
gpu_pool = queue.Queue()
for g in range(NGPU):
    gpu_pool.put(g)
with open(Q, "a") as f:
    f.write(f"[supp] start pending={len(tasks)}\n")
print("pending", [t[1] for t in tasks], flush=True)
def run(item):
    args, tag = item
    gpu = gpu_pool.get()
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH="/root/autodl-tmp/code/src", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(Q, "a") as f:
            f.write(f"[supp] {tag} start gpu{gpu}\n")
        with open(f"/root/autodl-tmp/logs_results/supp_{tag}.log", "w") as log:
            rc = subprocess.call([PY, NCM] + args, env=env, stdout=log, stderr=log)
        with open(Q, "a") as f:
            f.write(f"[supp] {tag} exit={rc}\n")
        print(tag, "exit", rc, flush=True)
    finally:
        gpu_pool.put(gpu)
with ThreadPoolExecutor(max_workers=NGPU) as ex:
    list(ex.map(run, tasks))
with open(Q, "a") as f:
    f.write("[supp] ALL DONE\n")
print("ALL DONE", flush=True)
