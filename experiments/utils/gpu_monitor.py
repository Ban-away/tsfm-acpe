# -*- coding: utf-8 -*-
"""GPU监控保活脚本：每5分钟检查3GPU状态，空闲时写标记文件。
用nohup挂在后台，不允许杀。

检查逻辑：
- 每5分钟检查nvidia-smi
- 如果某GPU利用率=0%且显存<100MiB持续2次（10分钟），写标记文件
- 标记文件: /tmp/gpu_idle_X.flag (X=GPU编号)
- 同时记录日志到 /tmp/gpu_monitor.log
"""
import subprocess, time, os, sys

LOG = "/tmp/gpu_monitor.log"
IDLE_THRESHOLD = 2  # 连续2次空闲（10分钟）才通知
idle_count = [0, 0, 0]  # 3个GPU的空闲计数

def check_gpus():
    """检查3GPU状态，返回利用率和显存列表"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", 
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        lines = result.stdout.strip().split("\n")
        gpus = []
        for line in lines:
            parts = [x.strip() for x in line.split(",")]
            idx = int(parts[0])
            util = int(parts[1])
            mem = int(parts[2])
            gpus.append((idx, util, mem))
        return gpus
    except:
        return []

def write_log(msg):
    ts = time.strftime("%H:%M:%S")
    with open(LOG, "a") as f:
        f.write(f"[{ts}] {msg}\n")
    print(f"[{ts}] {msg}", flush=True)

write_log("GPU监控启动，每5分钟检查一次")

while True:
    gpus = check_gpus()
    if not gpus:
        write_log("nvidia-smi失败，跳过")
        time.sleep(300)
        continue
    
    for idx, util, mem in gpus:
        is_idle = (util == 0 and mem < 100)
        
        if is_idle:
            idle_count[idx] += 1
            if idle_count[idx] >= IDLE_THRESHOLD:
                # 写标记文件
                flag_file = f"/tmp/gpu_idle_{idx}.flag"
                if not os.path.exists(flag_file):
                    with open(flag_file, "w") as f:
                        f.write(f"GPU{idx}空闲\n")
                        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
                    write_log(f"⚠️ GPU{idx}空闲！已写标记 {flag_file}")
                # 空闲时不重置计数，持续通知
            else:
                write_log(f"GPU{idx}空闲中({idle_count[idx]}/{IDLE_THRESHOLD}) util={util} mem={mem}MiB")
        else:
            if idle_count[idx] > 0:
                # 清除标记文件
                flag_file = f"/tmp/gpu_idle_{idx}.flag"
                if os.path.exists(flag_file):
                    os.remove(flag_file)
                    write_log(f"GPU{idx}恢复运行，清除标记")
            idle_count[idx] = 0
            # 只在非空闲时偶尔记录（每30分钟一次）
            if int(time.time()) % 1800 < 300:
                write_log(f"GPU{idx}运行中 util={util}% mem={mem}MiB")
    
    time.sleep(300)  # 5分钟
