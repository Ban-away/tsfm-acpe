# -*- coding: utf-8 -*-
"""严格航班隔离首轮动态接续调度器（9项各一次seed42,DS04已启动）。
空卡→下一pending组：DS07 full/no→DS02 full/no/CNN-AE→T19 HPTLPT full/no。
每项CPU预检通过即启动不等其他项,per-tag锁防重。CNN-AE走p1a_cnnae独立入口+键一致性预检;
T19 HPTLPT走t19_runner --noncross-flight复用原抽样索引筛除。DS07接续依据GPU空闲+T19旧队列自然退出(不依赖旧轮PASS)。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
OD = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
PY = "/root/miniconda3/bin/python"
PENDING = [
    ("ncm", "DS07", "full", "nc_DS07_full_s42"),
    ("ncm", "DS07", "no", "nc_DS07_no_s42"),
    ("ncm", "DS02", "full", "nc_DS02_full_s42"),
    ("ncm", "DS02", "no", "nc_DS02_no_s42"),
    ("cnnae", "DS02", "cnnae", "nc_DS02_cnnae_s42"),
    ("t19", "HPTLPT", "full", "t19_HPTLPT_full_s42"),
    ("t19", "HPTLPT", "no", "t19_HPTLPT_no_s42"),
]
launched = set()
def free_gpus():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [l.split(",")[0].strip() for l in out.strip().split("\n") if int(l.split(",")[1].strip()) < 500]
def running_tags():
    out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
    tags = set()
    for line in out.split("\n"):
        if "grep" in line:
            continue
        for kind, ds, arm, tag in PENDING:
            if tag in line or (f"--dataset {ds} --arm {arm}" in line) or (f"--variant {ds} --arm {arm}" in line):
                tags.add(tag)
    return tags
def cmd_for(kind, ds, arm, tag, gpu):
    if kind == "ncm":
        return [PY, f"{S}/t21_noncross_runner.py", "--dataset", ds, "--arm", arm, "--gpu", gpu, "--seed", "42", "--out-dir", OD]
    if kind == "cnnae":
        return [PY, f"{S}/p1a_cnnae.py", "--noncross-flight", "--key-check-tag", "nc_DS02_full_s42",
                "--tag", tag, "--gpu", gpu, "--seed", "42", "--out-dir", OD]
    if kind == "t19":
        return [PY, f"{S}/t19_runner.py", "--noncross-flight", "--variant", ds, "--arm", arm,
                "--gpu", gpu, "--seed", "42", "--out-dir", OD]
while PENDING:
    rt = running_tags(); fg = free_gpus()
    for item in PENDING[:]:
        kind, ds, arm, tag = item
        if tag in launched or tag in rt:
            continue
        if os.path.exists(f"{OD}/per_seed/{tag}.json") or os.path.exists(f"{OD}/per_seed/{tag}.FAILED.json"):
            PENDING.remove(item); continue
        if kind == "cnnae" and not os.path.exists(f"{OD}/configs/nc_DS02_full_s42.json"):
            continue
        if fg:
            gpu = fg.pop(0)
            subprocess.Popen(cmd_for(kind, ds, arm, tag, gpu),
                             stdout=open(f"{OD}/logs/sched_{tag}.log", "w"), stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
            launched.add(tag)
            print(f"launched {tag} GPU{gpu} {time.strftime('%F %T')}", flush=True)
            PENDING.remove(item)
    if not PENDING:
        break
    time.sleep(60)
print("SCHEDULER_ALL_LAUNCHED", flush=True)
