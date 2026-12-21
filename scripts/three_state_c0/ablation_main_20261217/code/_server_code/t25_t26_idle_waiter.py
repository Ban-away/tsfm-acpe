# -*- coding: utf-8 -*-
"""t25/t26诊断idle-gated等待器（用户16:47授权,仅准备待空闲不抢跑）。
4条件判卡：mem<500+无runner该卡+无正式链该卡+gpu_busy未占;交卡间隙/轮询空档/即将被正式队列用卡不算空闲。
正式队列优先：unified调度器PENDING未空(正式需资源)→诊断退让等待;正式队列释放(UNIFIED_ALL_TERMINAL)且GPU空闲→自动执行诊断。
独立锁/日志。不动正式调度器44178/队列/在训。t25 DS04 full/no seed456(~12-15min),t26 G4-repr DS02 seed42(~5-10min)。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
PY = "/root/miniconda3/bin/python"
T25D = f"{BASE}/DS04_456_diag"; T26D = f"{BASE}/G4_repr_diag"
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{BASE}/t25_t26_idle_waiter.log", "a") as f:
        f.write(line + "\n")
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1].strip()) for l in out.strip().split("\n")}
def formal_queue_busy():
    # 正式unified调度器仍在跑且有pending→正式需资源,诊断退让
    ps = ps_aux()
    unified_alive = any("t21_unified_scheduler.py" in l and "grep" not in l and "_fix" not in l for l in ps.split("\n"))
    if not unified_alive:
        return False   # 正式调度器已退出(队列完)→诊断可执行
    # unified日志UNIFIED_ALL_TERMINAL→队列完
    ulog = f"{BASE}/unified_scheduler.log"
    if os.path.exists(ulog) and "UNIFIED_ALL_TERMINAL" in open(ulog, errors="replace").read():
        return False
    return True   # 正式调度器在跑且未终态→正式需资源
def free_gpus():
    mem = gpu_mem(); ps = ps_aux(); free = []
    for g in ["0", "1", "2", "3"]:
        if mem.get(g, 99999) >= 500:
            continue
        if any(("t21_noncross_runner" in l or "t19_runner" in l or "p1a_cnnae" in l or "t25_ds04" in l or "t26_g4" in l)
               and f"--gpu {g}" in l and "grep" not in l for l in ps.split("\n")):
            continue
        if any(f"run_chain {g} " in l and "grep" not in l for l in ps.split("\n")):
            continue
        free.append(g)
    return free
try:
    os.mkdir(f"{BASE}/.t25_t26_idle_lock")
except FileExistsError:
    log("已有t25/t26等待器实例,退出"); sys.exit(0)
log("t25/t26 idle等待器启动,待正式队列释放+GPU空闲")
diag_done = set()
while True:
    if formal_queue_busy():
        time.sleep(120); continue   # 正式需资源,诊断退让
    fg = free_gpus()
    # t25 DS04 full/no seed456
    for arm in ["full", "no"]:
        tag = f"diag_DS04_{arm}_s456"
        if tag in diag_done or os.path.exists(f"{T25D}/per_seed/{tag}_diag_summary.json"):
            diag_done.add(tag); continue
        if fg:
            gpu = fg.pop(0)
            log(f"launch t25 {tag} GPU{gpu}")
            rc = subprocess.call([PY, f"{S}/t25_ds04_456_diag.py", "--arm", arm, "--gpu", gpu, "--out-dir", T25D],
                                 stdout=open(f"{T25D}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
            log(f"t25 {tag} exit={rc}")
            diag_done.add(tag)
    # t26 G4-repr DS02 seed42
    tag26 = "diag_G4_repr_s42"
    if tag26 not in diag_done and not os.path.exists(f"{T26D}/per_seed/{tag26}_diag_summary.json"):
        if fg:
            gpu = fg.pop(0)
            log(f"launch t26 {tag26} GPU{gpu}")
            rc = subprocess.call([PY, f"{S}/t26_g4_repr_diag.py", "--gpu", gpu, "--out-dir", T26D],
                                 stdout=open(f"{T26D}/logs/{tag26}.log", "w"), stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
            log(f"t26 {tag26} exit={rc}")
            diag_done.add(tag26)
    if len(diag_done) >= 3:
        log("t25/t26诊断全完成"); break
    time.sleep(120)
log("T25_T26_IDLE_WAITER_DONE")
