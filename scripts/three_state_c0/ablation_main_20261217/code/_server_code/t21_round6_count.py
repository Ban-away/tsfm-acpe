# -*- coding: utf-8 -*-
"""Codex05:34 round6唯一tag精确计数：成功(主json收敛+产物齐备)/失败/运行/待发,排除派生json(outer_exit/p1a_eval/blocked)及日志。"""
import os, json, glob, subprocess
B = "/root/autodl-tmp/code/runs/ablation_main_20261217"
R6 = f"{B}/T21_noncross_round6_N1"
tags = json.load(open(f"{R6}/first42_expected.json"))["tags"]
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
def running(tag):
    return any("p0_ncm.py" in l and f"--tag {tag}" in l and "grep" not in l for l in ps.split("\n"))
succ = []; fail = []; run = []; pend = []
for tag in tags:
    pp = f"{R6}/per_seed/{tag}.json"; fp = f"{R6}/per_seed/{tag}.FAILED.json"
    cfg = f"{R6}/configs/{tag}.json"
    if os.path.exists(fp):
        fail.append(tag); continue
    if os.path.exists(pp):
        d = json.load(open(pp))
        npz = d.get("raw_score_path"); ckpt = d.get("checkpoint_path")
        prod_ok = (npz and os.path.exists(npz)) and os.path.exists(cfg)
        if d.get("converged") and prod_ok:
            succ.append(tag); continue
    if running(tag):
        run.append(tag); continue
    pend.append(tag)
print(f"round6唯一tag计数(总{len(tags)}): 成功={len(succ)} 失败={len(fail)} 运行={len(run)} 待发={len(pend)}")
print("成功:", succ)
print("失败:", fail)
print("运行:", run)
print("待发:", pend[:8], "..." if len(pend) > 8 else "")
# 派生json误计核查
deriv = [os.path.basename(f) for f in glob.glob(f"{R6}/per_seed/*.json") if "outer_exit" in f or "p1a_eval" in f or "blocked" in f]
print("派生json(排除不计成功):", deriv)
json.dump({"success": succ, "failed": fail, "running": run, "pending": pend, "derived_excluded": deriv},
          open(f"{R6}/summary/round6_unique_count.json", "w"), ensure_ascii=False, indent=1)
print("ROUND6_COUNT_DONE")
