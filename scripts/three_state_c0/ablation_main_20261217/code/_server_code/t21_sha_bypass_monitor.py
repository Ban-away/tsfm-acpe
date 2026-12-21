# -*- coding: utf-8 -*-
"""Codex03:41只读旁路持续复核（round6已启动PID90281不重启不影响正式）：
持续核HEAD+p0_ncm SHA+runner SHA三者对照许可表+跨队列容量算例(含DS01在途)。只读不改不重启。"""
import os, sys, json, subprocess, time, io, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
P0 = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
RN = "38ee13f647d01a115dd518971851c5e3978427cc28f60ccffe2b27bc5c072f6d"
UPPER = int(0.5 * 1024**3); SAFETY = int(1.0 * 1024**3)
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{BASE}/sha_bypass_monitor.log", "a") as f:
        f.write(line + "\n")
def ps_aux():
    return subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def check():
    head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
    rn = hashlib.sha256(open(f"{S}/t21_noncross_runner.py", "rb").read()).hexdigest()
    sha_ok = head == VER and p0 == P0 and rn == RN
    ps = ps_aux()
    ds01 = sum(1 for l in ps.split("\n") if "p0_ncm.py" in l and "--tag nc_DS01" in l and "grep" not in l)
    t19 = sum(1 for l in ps.split("\n") if "t19_runner.py" in l and "--variant" in l and "grep" not in l)
    n1 = sum(1 for l in ps.split("\n") if "p0_ncm.py" in l and "--tag nc_" in l and "nc_DS01" not in l and "grep" not in l)
    cross = ds01 + t19 + n1
    st = os.statvfs("/root/autodl-tmp"); fb = st.f_bavail * st.f_frsize
    need = (cross + 1) * UPPER + SAFETY
    log(f"SHA三者={'PASS' if sha_ok else 'FAIL'} HEAD={head[:8]} p0={p0[:8]} runner={rn[:8]} | 跨队列在途DS01={ds01}/T19={t19}/N1={n1}计{cross} free={fb/1024**3:.2f}GiB 需(含DS01在途+新1)×0.5上界+safety={need/1024**3:.2f}GiB {'可发' if fb>=need else '等待'}")
    return sha_ok
try:
    os.mkdir(f"{BASE}/.sha_bypass_lock")
except FileExistsError:
    log("已有SHA旁路实例,退出"); sys.exit(0)
log("SHA只读旁路持续复核启动(round6不重启)")
while True:
    check()
    time.sleep(300)
