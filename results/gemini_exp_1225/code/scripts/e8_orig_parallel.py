"""e8_orig_parallel.py — E8-Orig全微调编排器（14子集×5种子，GPU-bound动态work-stealing）。
动态GPU槽队列（闲卡即领待跑job，修复rr+sem阻塞busy卡留闲卡缺陷）。每卡workers-per-gpu槽（默认1独占）。
忠实原方案8100步预算（EP=ceil(8100/ceil(n_train/64))），最终轮权重，双口径残差。
每跑.claim互斥+skip-if-verified（原脚本内置）；孤儿finetune子进程继续完成不丢进度。
gate2/3过后方可启动正式训练。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALL14 = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c", "HPC", "HPT", "HPTLPT", "LPCHPC", "ALL"]
DYN = Path("/root/autodl-tmp/dyn_1360226")
E8D = Path("/root/autodl-tmp/e8_1224")
SCRIPT = E8D / "e8_orig_finetune.py"


def ep_budget(fam):
    info = np.load(DYN / f"{fam}.npz")["info"]
    n_train = int((info[:, 0] == 0).sum())
    steps_per_ep = math.ceil(n_train / 64)
    return max(1, math.ceil(8100 / steps_per_ep)), n_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL14)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2024])
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--job-timeout", type=int, default=14400)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    gpus = [g.strip() for g in args.gpus.split(",")]
    jobs = []
    for fam in args.datasets:
        ep, ntr = ep_budget(fam)
        for seed in args.seeds:
            resid = E8D / f"{fam}.e8_{seed}.npy"
            if resid.exists():
                try:
                    e = np.load(resid); meta = np.load(DYN / f"{fam}.meta.npz")
                    if e.shape == (len(meta["info"]), 5) and np.isfinite(e).all():
                        continue
                except Exception:
                    pass
            jobs.append((fam, seed, ep, ntr))
    jobs.sort(key=lambda j: -j[3])
    print(f"[e8orig] pending={len(jobs)} gpus={gpus} workers/gpu={args.workers_per_gpu} (dynamic work-stealing)", flush=True)
    if args.dry_run:
        for fam, seed, ep, ntr in jobs[:20]:
            print(f"  {fam}.e8_{seed} EP={ep} n_train={ntr}", flush=True)
        print("[e8orig] DRY RUN", flush=True)
        return
    if not jobs:
        print("[e8orig] nothing pending", flush=True)
        return
    logdir = Path("/root/autodl-tmp/gemini_exp_1225/logs_e8orig"); logdir.mkdir(parents=True, exist_ok=True)
    # 动态GPU槽队列：闲卡即领job
    slots = queue.Queue()
    for g in gpus:
        for _ in range(args.workers_per_gpu):
            slots.put(g)
    fails = []; fl = threading.Lock(); done = {"n": 0}; t0 = time.time()
    total = len(jobs)

    def run(job):
        fam, seed, ep, ntr = job
        gpu = slots.get()  # 阻塞直到有空闲GPU槽（动态分配，无rr绑卡）
        try:
            env = dict(os.environ)
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
            cmd = [sys.executable, str(SCRIPT), "--family", fam, "--seed", str(seed), "--gpu", gpu, "--ep", str(ep)]
            with open(logdir / f"{fam}.e8_{seed}.driver.log", "w") as lf:
                try:
                    rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=args.job_timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
        finally:
            slots.put(gpu)
        with fl:
            done["n"] += 1
            if rc != 0:
                fails.append({"family": fam, "seed": seed, "gpu": gpu, "exit": rc})
            print(f"[e8orig] {done['n']}/{total} {fam}.e8_{seed} gpu{gpu} exit={rc} elapsed={round(time.time()-t0)}s", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.workers_per_gpu * len(gpus)) as ex:
        list(ex.map(run, jobs))
    import pandas as pd
    pd.DataFrame(fails, columns=["family", "seed", "gpu", "exit"]).to_csv("/root/autodl-tmp/gemini_exp_1225/e8orig_failed.csv", index=False)
    print(f"[e8orig] DONE elapsed={round(time.time()-t0)}s failures={len(fails)}", flush=True)
    if fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
