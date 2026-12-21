# -*- coding: utf-8 -*-
"""T17 LOO机组级留一runner（用户mandate储备,DS02训练[2,5,10,16,18]每次留1台5折,full×3种子42/123/456=15）。
exec补丁p0_ncm的tu为LOO 4机组（复用p0_ncm全训练/strict-stats/noncross/p1a300）,统计与P99自动排除留出机,
测试[11,14,15,20]单列。锁HEAD5f7c72a/p0SHA8835088。独立目录T17_loo。
用法: python t17_loo_runner.py --fold-unit 2 --seed 42 --gpu 1
"""
import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import argparse
pa = argparse.ArgumentParser()
pa.add_argument("--fold-unit", type=int, required=True, choices=[2, 5, 10, 16, 18])
pa.add_argument("--seed", type=int, required=True, choices=[42, 123, 456])
pa.add_argument("--gpu", default="1")
a = pa.parse_args()
S = "/root/autodl-tmp/code/scripts/three_state_c0"
T17 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo"
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{T17}/{sub}", exist_ok=True)
ALL = [2, 5, 10, 16, 18]
loo = [u for u in ALL if u != a.fold_unit]
tag = f"t17_loo_leave{a.fold_unit}_full_s{a.seed}"
src = open(f"{S}/p0_ncm.py", encoding="utf-8").read()
old = "tu = [2,5,10,16,18]; TEST = [11,14,15,20]"
assert old in src, "p0_ncm tu行未找到,版本不符"
src = src.replace(old, f"tu = {loo}; TEST = [11,14,15,20]   # T17 LOO留{a.fold_unit}")
sys.argv = ["p0_ncm.py", "--exp", "finetune", "--dataset", "DS02", "--seed", str(a.seed),
            "--strict-stats", "--noncross-flight", "--p1a", "--ep", "300", "--gpu", a.gpu,
            "--out-dir", T17, "--tag", tag, "--save-ckpt", "full"]
print(f"[T17 LOO] leave{a.fold_unit} tu={loo} seed={a.seed} gpu={a.gpu} tag={tag}", flush=True)
# per-tag锁防多链重复（GPU0/2链共享leave18）
lock = f"{T17}/.lock_{tag}"
try:
    os.mkdir(lock)
except FileExistsError:
    print(f"[T17 LOO] {tag} 锁存在（他链在跑/已跑）,跳过", flush=True); sys.exit(0)
# 已有可信终态跳过
if os.path.exists(f"{T17}/per_seed/{tag}.json"):
    print(f"[T17 LOO] {tag} 已终态,跳过", flush=True); sys.exit(0)
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu   # p0_ncm用device_map=cuda依赖外部隔离,exec前设物理GPU
g = {"__name__": "__main__", "__file__": f"{S}/p0_ncm.py"}
exec(compile(src, f"{S}/p0_ncm.py", "exec"), g)
