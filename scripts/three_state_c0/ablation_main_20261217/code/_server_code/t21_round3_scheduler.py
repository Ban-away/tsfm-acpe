# -*- coding: utf-8 -*-
"""DS02 round3安全守候调度器v2（Codex14:54防抢卡OOM）。
安全判空：逐卡mem<500 + 无runner --gpu该卡 + 无round2链run_chain该卡bash + round3自身gpu占用映射未占。
PENDING按种子full/no交错(s123 full/no→s456...)。CNN-AE须同种子full成功且config+per_seed+npz齐全;full失败→依赖阻塞。
监控子进程退出码非零→FAILED不重训。单实例。不干预round2。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R3 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round3_DS02"
R2 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round2"
PY = "/root/miniconda3/bin/python"
SEEDS = [123, 456, 789, 2024]
# 按种子full/no交错,CNN-AE随同种子full后
PENDING = []
for s in SEEDS:
    PENDING.append(("ncm", "full", s, f"nc_DS02_full_s{s}"))
    PENDING.append(("ncm", "no", s, f"nc_DS02_no_s{s}"))
    PENDING.append(("cnnae", "cnnae", s, f"nc_DS02_cnnae_s{s}"))
gpu_busy = {}   # gpu -> tag (round3自身占用)
procs = {}      # tag -> (Popen, gpu)
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1].strip()) for l in out.strip().split("\n")}
def safe_free_gpus(simulate_memclear=None):
    mem = gpu_mem(); ps = ps_aux()
    free = []
    for g in ["0", "1", "2", "3"]:
        m = mem.get(g, 99999)
        if simulate_memclear is not None and g in simulate_memclear:
            m = simulate_memclear[g]   # 模拟显存清空
        if m >= 500:
            continue
        if g in gpu_busy:
            continue
        # 无runner --gpu该卡
        if f"--gpu {g}" in ps and ("t21_noncross_runner" in ps or "t19_runner" in ps or "p1a_cnnae" in ps):
            # 精确检该卡runner
            busy = False
            for line in ps.split("\n"):
                if ("t21_noncross_runner" in line or "t19_runner" in line or "p1a_cnnae" in line) and f"--gpu {g}" in line and "grep" not in line:
                    busy = True
            if busy:
                continue
        # 无round2链run_chain该卡bash存活
        chain_alive = False
        for line in ps.split("\n"):
            if f"run_chain {g} " in line and "grep" not in line:
                chain_alive = True
        if chain_alive:
            continue
        free.append(g)
    return free
def terminal(tag):
    return os.path.exists(f"{R3}/per_seed/{tag}.json") or os.path.exists(f"{R3}/per_seed/{tag}.FAILED.json")
def full_ready(s):
    # 同种子full成功且config+per_seed+npz齐全
    tag = f"nc_DS02_full_s{s}"
    psp = f"{R3}/per_seed/{tag}.json"; cfgp = f"{R3}/configs/{tag}.json"
    if not (os.path.exists(psp) and os.path.exists(cfgp)):
        return False
    ps = json.load(open(psp))
    if not ps.get("converged"):
        return False
    npzp = ps.get("raw_score_path")
    return bool(npzp and os.path.exists(npzp))
def full_failed(s):
    return os.path.exists(f"{R3}/per_seed/nc_DS02_full_s{s}.FAILED.json")
def cmd_for(kind, arm, s, tag, gpu):
    if kind == "ncm":
        return [PY, f"{S}/t21_noncross_runner.py", "--dataset", "DS02", "--arm", arm, "--gpu", gpu, "--seed", str(s), "--out-dir", R3]
    return [PY, f"{S}/p1a_cnnae.py", "--noncross-flight", "--key-check-tag", f"nc_DS02_full_s{s}",
            "--tag", tag, "--gpu", gpu, "--seed", str(s), "--out-dir", R3]
# 单实例锁
try:
    os.mkdir(f"{R3}/.scheduler_lock")
except FileExistsError:
    print("已有round3调度器实例,退出", flush=True); sys.exit(0)
while True:
    for tag, (p, g) in list(procs.items()):
        rc = p.poll()
        if rc is not None:
            if rc != 0 and not terminal(tag):
                json.dump({"tag": tag, "exit_code": rc, "status": "failed", "time": time.strftime("%F %T")},
                          open(f"{R3}/per_seed/{tag}.FAILED.json", "w"))
                print(f"[{tag}] exit={rc}→FAILED不重训", flush=True)
            gpu_busy.pop(g, None); del procs[tag]
    fg = safe_free_gpus()
    for item in PENDING[:]:
        kind, arm, s, tag = item
        if terminal(tag):
            PENDING.remove(item); continue
        if tag in procs:
            continue
        if kind == "cnnae":
            if full_failed(s):
                continue   # full失败→依赖阻塞,不假完成
            if not full_ready(s):
                continue
        if fg:
            gpu = fg.pop(0)
            p = subprocess.Popen(cmd_for(kind, arm, s, tag, gpu),
                                 stdout=open(f"{R3}/logs/sched_{tag}.log", "w"), stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src"))
            procs[tag] = (p, gpu); gpu_busy[gpu] = tag
            print(f"launched {tag} GPU{gpu} pid={p.pid} {time.strftime('%F %T')}", flush=True)
    if not PENDING and not procs:
        break
    time.sleep(120)
print("ROUND3_ALL_TERMINAL", flush=True)
