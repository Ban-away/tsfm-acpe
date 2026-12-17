# -*- coding: utf-8 -*-
"""通用本地监视器：轮询服务器指定组目录直到 tags 全部终态。
用法: WATCH_OUT=<组目录> WATCH_MIN=<分钟> python watch_runs.py <tag1> <tag2> ..."""
import os, sys, time, paramiko

HOST, PORT, USER = "connect.nmb2.seetacloud.com", 37689, "root"
OUT = os.environ.get("WATCH_OUT", "/root/autodl-tmp/code/runs/ablation_main_20261217/G2_strict_vae")
TAGS = sys.argv[1:]
assert TAGS, "need tags"

def conn(retries=5):
    for i in range(retries):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=USER, password=os.environ["SSHPASS"],
                      timeout=30, allow_agent=False, look_for_keys=False)
            return c
        except Exception as e:
            if i == retries - 1:
                raise
            print(f"conn retry {i+1}: {e}", flush=True)
            time.sleep(30)

t_end = time.time() + float(os.environ.get("WATCH_MIN", "70")) * 60
done = {}
while time.time() < t_end:
    try:
        c = conn()
        cmd = (f"for t in {' '.join(TAGS)}; do "
               f"if [ -f {OUT}/per_seed/$t.json ]; then echo \"$t DONE\"; "
               f"elif [ -f {OUT}/per_seed/$t.FAILED.json ]; then echo \"$t FAILED\"; "
               f"else echo \"$t RUNNING $(tail -c 300 {OUT}/logs/$t.log 2>/dev/null | tr '\\n' ' ' | tail -c 160)\"; fi; done; "
               f"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader")
        _, o, e = c.exec_command(cmd, timeout=60)
        out = o.read().decode("utf-8", "replace")
        c.close()
    except Exception as e:
        print(f"poll error, retry next cycle: {e}", flush=True)
        time.sleep(120)
        continue
    print(f"--- {time.strftime('%H:%M:%S')} ---")
    print(out, flush=True)
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] in TAGS and len(parts) > 1 and parts[1] in ("DONE", "FAILED"):
            done[parts[0]] = parts[1]
    if len(done) == len(TAGS):
        print("WATCH_COMPLETE:", done, flush=True)
        sys.exit(0 if all(v == "DONE" for v in done.values()) else 1)
    time.sleep(120)
print("WATCH_TIMEOUT", done, flush=True)
sys.exit(2)
