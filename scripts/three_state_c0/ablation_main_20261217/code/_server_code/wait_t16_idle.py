# -*- coding: utf-8 -*-
import os, subprocess, sys, time
env = dict(os.environ, PYTHONIOENCODING="utf-8", SSHPASS="wijmdReHpwdx")
SSH = r"D:\weixw\Documents\deepseek-harness\default-workspace\ssh_run.py"
CMD = ("ps aux | grep t16_runner | grep -v grep | wc -l; "
       "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; "
       "ls /root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched/per_seed/*.json 2>/dev/null | wc -l")
deadline = time.time() + 70 * 60
while time.time() < deadline:
    r = subprocess.run([sys.executable, SSH, CMD, "60"], env=env, capture_output=True, encoding="utf-8", errors="replace")
    lines = [x for x in r.stdout.strip().splitlines() if x.strip()]
    try:
        nproc = int(lines[0]); mems = [int(x) for x in lines[1:4]]; nterm = int(lines[4])
    except Exception:
        time.sleep(90); continue
    idle = nproc == 0 and all(m < 500 for m in mems)
    print(f"{time.strftime('%H:%M:%S')} t16_runner={nproc} mem={mems} terminal={nterm} idle={idle}", flush=True)
    if idle:
        print("T16_ALL_IDLE", flush=True); sys.exit(0)
    time.sleep(90)
print("WAIT_TIMEOUT", flush=True)
