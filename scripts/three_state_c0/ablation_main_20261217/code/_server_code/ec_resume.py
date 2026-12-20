# -*- coding: utf-8 -*-
# E-C 迁移恢复脚本：跳过已有结果(JSON或.diverged)的任务，仅跑剩余，按 NGPU 并行。重启加卡后 NGPU=3。
import os, glob, subprocess
from concurrent.futures import ThreadPoolExecutor

OUT = glob.glob("/root/autodl-tmp/logs_results/E2_*")[0]
E2 = "/root/autodl-tmp/scripts/e2_transfer_v2.py"
PY = "/root/miniconda3/bin/python"
NGPU = int(os.environ.get("NGPU", "2"))
Q = "/root/autodl-tmp/logs_results/program_queue.log"

tasks = []
for init in ["pretrained", "random"]:
    for ds in ["DS01", "DS03"]:
        for s in [42, 123, 456]:
            tag = f"e2v2_{init}_{ds}_to_DS02_seed{s}"
            done = os.path.exists(f"{OUT}/{tag}.json") or os.path.exists(f"{OUT}/{tag}.json.diverged")
            if not done:
                tasks.append((init, ds, s, tag))

with open(Q, "a") as f:
    f.write(f"[resume] NGPU={NGPU} pending={[t[3] for t in tasks]}\n")
print("pending:", [t[3] for t in tasks], flush=True)

def run(item):
    idx, (init, ds, s, tag) = item
    gpu = idx % NGPU
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH="/root/autodl-tmp/code/src")
    with open(Q, "a") as f:
        f.write(f"[resume] {tag} start gpu{gpu}\n")
    with open(f"/root/autodl-tmp/logs_results/resume_{tag}.log", "w") as log:
        rc = subprocess.call([PY, E2, "--train_ds", ds, "--test_ds", "DS02", "--init", init, "--seed", str(s)], env=env, stdout=log, stderr=log)
    with open(Q, "a") as f:
        f.write(f"[resume] {tag} exit={rc}\n")
    print(tag, "exit", rc, flush=True)

with ThreadPoolExecutor(max_workers=NGPU) as ex:
    list(ex.map(run, enumerate(tasks)))

with open(Q, "a") as f:
    f.write("[resume] ALL DONE\n")
print("ALL DONE", flush=True)
