# -*- coding: utf-8 -*-
# 头LR三态鲁棒性扫描:finetune/random_init/freeze × 头LR{1e-3,5e-3,1e-2} × 3种子,EP100。GPU池(NGPU env)。
import os, subprocess, queue
from concurrent.futures import ThreadPoolExecutor
RES = "/root/autodl-tmp/code/runs/full_validation"
NCM = "/root/autodl-tmp/scripts/p0_ncm.py"
PY = "/root/miniconda3/bin/python"
NGPU = int(os.environ.get("NGPU", "3"))
Q = "/root/autodl-tmp/logs_results/program_queue.log"
HEAD_LRS = [("1e-3", 1e-3), ("5e-3", 5e-3), ("1e-2", 1e-2)]
STATES = [("ft", "finetune", "1e-3"), ("rd", "random_init", "1e-4"), ("fz", "freeze", None)]
tasks = []
for st, exp, enc_lr in STATES:
    for hl_name, hl in HEAD_LRS:
        for s in [42, 123, 456]:
            tag = f"hlr_{st}_lr{hl_name}_s{s}"
            if os.path.exists(f"{RES}/p0_unified_{tag}.json"):
                continue
            args = ["--dataset", "DS02", "--exp", exp, "--ep", "100", "--lr-head", str(hl), "--head-clip", "--seed", str(s), "--tag", tag]
            if enc_lr:
                args += ["--lr-enc", enc_lr]
            tasks.append((args, tag))
gpu_pool = queue.Queue()
for g in range(NGPU):
    gpu_pool.put(g)
with open(Q, "a") as f:
    f.write(f"[hlr] start pending={len(tasks)} NGPU={NGPU}\n")
print("pending", len(tasks), [t[1] for t in tasks], flush=True)
def run(item):
    args, tag = item
    gpu = gpu_pool.get()
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH="/root/autodl-tmp/code/src", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(Q, "a") as f:
            f.write(f"[hlr] {tag} start gpu{gpu}\n")
        with open(f"/root/autodl-tmp/logs_results/hlr_{tag}.log", "w") as log:
            rc = subprocess.call([PY, NCM] + args, env=env, stdout=log, stderr=log)
        with open(Q, "a") as f:
            f.write(f"[hlr] {tag} exit={rc}\n")
        print(tag, "exit", rc, flush=True)
    finally:
        gpu_pool.put(gpu)
with ThreadPoolExecutor(max_workers=NGPU) as ex:
    list(ex.map(run, tasks))
with open(Q, "a") as f:
    f.write("[hlr] ALL DONE\n")
print("ALL DONE", flush=True)
