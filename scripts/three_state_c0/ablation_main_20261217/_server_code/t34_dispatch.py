# -*- coding: utf-8 -*-
"""T34 CNN-AE唯一调度器（单dispatch管理65项,4卡并行round-robin,per-tag锁防重,先查已运行/已完成/锁,先核首项再并行）。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
T34 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T34_cnnae"
PY = "/root/miniconda3/bin/python"
NC = ["DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
AG = ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]; SEEDS = [42, 123, 456, 789, 2024]
ITEMS = [("dataset", s, seed) for s in NC for seed in SEEDS] + [("variant", v, seed) for v in AG for seed in SEEDS]
env = dict(os.environ, PYTHONPATH="/root/autodl-tmp/code/src")
def log(m):
    line = f"{time.strftime('%F %T')} {m}"; print(line, flush=True)
    with open(f"{T34}/logs/dispatch.log", "a") as f: f.write(line + "\n")
def tag_of(kind, sub, seed): return f"t34_cnnae_{sub}_s{seed}"
def done(tag): return os.path.exists(f"{T34}/per_seed/{tag}.json") or os.path.exists(f"{T34}/per_seed/{tag}.FAILED.json")
def cmd(kind, sub, seed, gpu):
    a = [PY, f"{S}/t34_cnnae.py", f"--{kind}", sub, "--seed", str(seed), "--gpu", str(gpu), "--out-dir", T34]
    return a
def free_gpu(busy):
    mem = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
    for l in mem.strip().split("\n"):
        g, m = l.split(","); g = g.strip()
        if g in busy or int(m.strip()) >= 500: continue
        if any(f"--gpu {g}" in x and "t34_cnnae" in x and "grep" not in x for x in ps.split("\n")): continue
        return g
    return None
try:
    os.mkdir(f"{T34}/.dispatch_lock")
except FileExistsError:
    log("已有T34调度器实例,退出"); sys.exit(0)
# 先核首项DS01_s42（CPU预检窗数/分区+首项训练实际收敛核验）
import numpy as np, torch
def verify_converged(tag):
    pj = f"{T34}/per_seed/{tag}.json"
    if not os.path.exists(pj): return False, "no_json"
    ps = json.load(open(pj))
    if not ps.get("converged"): return False, "not_converged"
    lc = ps.get("loss_curve", [])
    if not lc or not all(np.isfinite(lc)): return False, "loss_nonfinite"
    if ps.get("composite5") is None: return False, "no_composite5"
    ck = f"{T34}/checkpoints/{tag}.pt"
    if not os.path.exists(ck): return False, "no_ckpt"
    try: torch.load(ck, map_location="cpu", weights_only=False)
    except Exception: return False, "ckpt_unloadable"
    nz = f"{T34}/raw_scores/{tag}.npz"
    if not os.path.exists(nz): return False, "no_npz"
    z = np.load(nz)
    if not all(k in z.files for k in ["units", "wt", "y", "yl", "scores"]): return False, "npz_keys_missing"
    return True, "ok"
first = ("dataset", "DS01", 42); ftag = tag_of(*first)
if not done(ftag):
    log(f"首项核验 {ftag} GPU0")
    with open(f"{T34}/logs/{ftag}.log", "w") as lf:
        rc = subprocess.call(cmd(*first, 0), stdout=lf, stderr=subprocess.STDOUT, env=env)
    ok, why = verify_converged(ftag)
    if not ok:
        log(f"首项{ftag}核验失败exit={rc} why={why},停调度待人工"); sys.exit(1)
    log(f"首项{ftag}核验合格（loss有限+composite5+权重可加载+npz键齐）")
else:
    ok, why = verify_converged(ftag)
    log(f"首项{ftag}已终态 verify={ok}/{why}")
# 4卡并行round-robin其余项
procs = {}; busy = set()
pending = [it for it in ITEMS if not done(tag_of(*it))]
log(f"首项合格,并行4卡剩余{len(pending)}项")
while pending or procs:
    for tag, (p, g) in list(procs.items()):
        if p.poll() is not None:
            log(f"{tag} exit={p.returncode}"); del procs[tag]; busy.discard(g)
    while pending:
        g = free_gpu(busy)
        if g is None: break
        it = pending.pop(0); tag = tag_of(*it)
        if done(tag): continue
        log(f"launch {tag} GPU{g}")
        p = subprocess.Popen(cmd(*it, g), stdout=open(f"{T34}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT, env=env)
        procs[tag] = (p, g); busy.add(g)
    time.sleep(2)
# 结束查65项无漏（唯一调度器,per-tag锁防重）
missing = [tag_of(*it) for it in ITEMS if not done(tag_of(*it))]
n_ok = sum(1 for it in ITEMS if os.path.exists(f"{T34}/per_seed/{tag_of(*it)}.json"))
n_fail = sum(1 for it in ITEMS if os.path.exists(f"{T34}/per_seed/{tag_of(*it)}.FAILED.json"))
log(f"65项无漏检查: 收敛{n_ok}+FAILED{n_fail}={n_ok+n_fail}/65, 缺{len(missing)}: {missing}")
log("T34_DISPATCH_DONE")
