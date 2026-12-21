# -*- coding: utf-8 -*-
"""Codex16:13:25服务器实际入口核验：t21_noncross_runner SHA/split_flag/EXPECTED/DS03-08a official-split实证+DS04/07/DS02不变+T19三分区哈希。"""
import hashlib, json, re, subprocess, h5py, numpy as np
S = "/root/autodl-tmp/code/scripts/three_state_c0"
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
runner = open(f"{S}/t21_noncross_runner.py", encoding="utf-8").read()
print("t21_noncross_runner SHA256=", hashlib.sha256(open(f"{S}/t21_noncross_runner.py", "rb").read()).hexdigest())
# split_flag行
sf = [l.strip() for l in runner.split("\n") if "split_flag =" in l]
print("split_flag line:", sf)
# EXPECTED N1条目
for ds in ["DS01", "DS03", "DS05", "DS06", "DS08a", "DS08c", "DS04", "DS07", "DS02"]:
    print(f"EXPECTED has {ds}:", f'"{ds}":' in runner)
# 模拟各ds split_flag（解析tuple）
m = re.search(r'split_flag = \["--official-split"\] if args\.dataset in \(([^)]+)\)', runner)
tuple_ds = [x.strip().strip('"\'') for x in m.group(1).split(",")] if m else []
print("official-split tuple:", tuple_ds)
for ds in ["DS03", "DS08a", "DS01", "DS05", "DS06", "DS08c", "DS04", "DS07", "DS02"]:
    flag = ["--official-split"] if ds in tuple_ds else []
    print(f"  {ds} split_flag={flag}")
# DS03/DS08a官方分区实证（h5）
for ds, fn in [("DS03", "N-CMAPSS_DS03-012.h5"), ("DS08a", "N-CMAPSS_DS08a-009.h5")]:
    f = h5py.File(f"{DATA}/{fn}", "r")
    dev = sorted(np.unique(f["A_dev"][:, 0]).astype(int).tolist()); test = sorted(np.unique(f["A_test"][:, 0]).astype(int).tolist())
    f.close()
    print(f"{ds} official dev={dev} test={test}")
# DS04/07/DS02逻辑不变核验：split_flag DS04/07仍official,DS02仍custom
print("DS04/07 official unchanged:", "DS04" in tuple_ds and "DS07" in tuple_ds)
print("DS02 custom (no official):", "DS02" not in tuple_ds)
# T19三分区哈希
t19 = open(f"{S}/t19_runner.py", encoding="utf-8").read()
print("T19 part_hash_3way present:", "part_hash_3way" in t19)
print("T19 3way formula:", [l.strip() for l in t19.split("\n") if "part_hash_3way = hashlib" in l])
print("HEAD=", subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
print("VERIFY_SERVER_ENTRY_DONE")
