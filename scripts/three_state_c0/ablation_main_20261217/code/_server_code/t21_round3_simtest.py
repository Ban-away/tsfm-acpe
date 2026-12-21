# -*- coding: utf-8 -*-
"""round3安全判空模拟切换自测：round2链存活+显存清空场景→不误交卡。"""
import subprocess
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1].strip()) for l in out.strip().split("\n")}
def safe_free_gpus(simulate_memclear=None, gpu_busy=None):
    gpu_busy = gpu_busy or {}
    mem = gpu_mem(); ps = ps_aux(); free = []
    for g in ["0", "1", "2", "3"]:
        m = mem.get(g, 99999)
        if simulate_memclear and g in simulate_memclear:
            m = simulate_memclear[g]
        if m >= 500 or g in gpu_busy:
            continue
        busy = False
        for line in ps.split("\n"):
            if ("t21_noncross_runner" in line or "t19_runner" in line or "p1a_cnnae" in line) and f"--gpu {g}" in line and "grep" not in line:
                busy = True
        if busy:
            continue
        chain_alive = any(f"run_chain {g} " in line and "grep" not in line for line in ps.split("\n"))
        if chain_alive:
            continue
        free.append(g)
    return free
results = []
# 场景1：round2链存活+模拟全卡显存清空→不应误交任何卡
free = safe_free_gpus(simulate_memclear={"0": 4, "1": 4, "2": 4, "3": 4})
results.append(("memclear_chain_alive_no_misalloc", free == [], f"free={free}"))
# 场景2：gpu_busy占用→不交
free2 = safe_free_gpus(simulate_memclear={"0": 4}, gpu_busy={"0": "x"})
results.append(("gpu_busy_no_alloc", "0" not in free2, f"free={free2}"))
# 场景3：真实当前显存（round2在训满）→无空卡
free3 = safe_free_gpus()
results.append(("real_round2_busy_no_free", free3 == [], f"free={free3}"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("ROUND3_SIMTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
