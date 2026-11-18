#!/usr/bin/env python3
"""E5启动器：用glob找正确路径。"""
import glob, os, subprocess

e5_scripts = glob.glob("/root/autodl-tmp/code/experiments/supplement/E5*/e5*.py")
print(f"E5脚本: {e5_scripts}")

if not e5_scripts:
    print("ERROR: 找不到E5脚本")
    exit(1)

e5_script = e5_scripts[0]
e5_out_dirs = glob.glob("/root/autodl-tmp/logs_results/E5*")
out_dir = e5_out_dirs[0] if e5_out_dirs else "/root/autodl-tmp/logs_results/E5_output"
os.makedirs(out_dir, exist_ok=True)

env = {
    "CUDA_VISIBLE_DEVICES": "1",
    "PYTHONPATH": "/root/autodl-tmp/code/src",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONUNBUFFERED": "1",
    "PATH": "/root/miniconda3/bin:/usr/bin:/bin",
}

log_file = os.path.join(out_dir, "e5_transient.log")
print(f"启动: {e5_script} --gpu 1 --seed 42, 日志: {log_file}")

with open(log_file, "w") as lf:
    p = subprocess.Popen(
        ["/root/miniconda3/bin/python", e5_script, "--gpu", "1", "--seed", "42"],
        stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, **env}
    )
    print(f"E5 PID: {p.pid}")
