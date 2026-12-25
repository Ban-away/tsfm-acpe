"""stage4_parallel.py — E8冠军配置高并发编排（14子集×5种子=70 job，每job跑5方法）。
小头CPU-bound多进程并行；skip-if-exists断点续跑；.claim互斥；OMP=1。
E8-Orig全微调（GPU-bound）由 e8_orig_parallel.py 独占卡另行编排。
gate2/3过后方可启动正式训练。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALL14 = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c", "HPC", "HPT", "HPTLPT", "LPCHPC", "ALL"]
FAM_SIZE = {"ALL": 6, "HPTLPT": 5, "HPC": 4, "HPT": 4, "LPCHPC": 4, "DS08c": 3, "DS08a": 3, "DS07": 3, "DS04": 2, "DS02": 1, "DS01": 2, "DS03": 3, "DS05": 3, "DS06": 3}
METHODS = ["lagInteract_ridge", "full_zero_withD", "cnn_ae", "A4_plusDQKS", "B5_flagship_BAD_chronos2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--datasets", nargs="+", default=ALL14)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2024])
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=6)
    ap.add_argument("--job-timeout", type=int, default=7200)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    gpus = [g.strip() for g in args.gpus.split(",")]
    d = args.out_root / "e8_champions"
    jobs = []
    for fam in args.datasets:
        for s in args.seeds:
            if not all((d / f"{fam}.{m}_s{s}.unit.csv").exists() for m in METHODS):
                jobs.append((fam, s))
    jobs.sort(key=lambda j: (-FAM_SIZE.get(j[0], 0), j[1]))
    print(f"[e8champ] pending={len(jobs)} gpus={gpus} workers/gpu={args.workers_per_gpu} total={args.workers_per_gpu*len(gpus)}", flush=True)
    if args.dry_run:
        for fam, s in jobs[:15]:
            print(f"  {fam}_s{s}", flush=True)
        print("[e8champ] DRY RUN", flush=True)
        return
    if not jobs:
        print("[e8champ] nothing pending", flush=True)
        return
    mk0 = args.out_root / "markers_stage4"; mk0.mkdir(parents=True, exist_ok=True)
    orch = mk0 / "e8champ.claim"
    try:
        fd = os.open(str(orch), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
    except FileExistsError:
        print("[e8champ] already claimed", flush=True); return
    mk = mk0 / "jobs"; mk.mkdir(parents=True, exist_ok=True)
    logdir = args.out_root / "logs_stage4" / "jobs"; logdir.mkdir(parents=True, exist_ok=True)
    gpu_sems = {g: threading.Semaphore(args.workers_per_gpu) for g in gpus}
    rr = {"i": 0}; rr_lock = threading.Lock(); fails = []; fl = threading.Lock(); done = {"n": 0}; t0 = time.time()

    def run(job):
        fam, s = job
        jtag = f"{fam}_s{s}"
        claim = mk / f"{jtag}.claim"
        try:
            fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError:
            return
        with rr_lock:
            gpu = gpus[rr["i"] % len(gpus)]; rr["i"] += 1
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_OFFLINE="1")
        cmd = [sys.executable, str(ROOT / "scripts" / "e8_champions.py"), "--datasets", fam, "--only-seed", str(s),
               "--out-root", str(args.out_root), "--models-root", str(args.models_root), "--seeds", str(s)]
        with gpu_sems[gpu]:
            with open(logdir / f"{jtag}.log", "w") as lf:
                try:
                    rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=args.job_timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
        with fl:
            done["n"] += 1
            if rc != 0:
                fails.append({"job": jtag, "gpu": gpu, "exit": rc})
                try:
                    claim.unlink()
                except FileNotFoundError:
                    pass
            if done["n"] % 5 == 0 or rc != 0:
                print(f"[e8champ] {done['n']}/{len(jobs)} {jtag} gpu{gpu} exit={rc} elapsed={round(time.time()-t0)}s", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.workers_per_gpu * len(gpus)) as ex:
        list(ex.map(run, jobs))
    import pandas as pd
    pd.DataFrame(fails, columns=["job", "gpu", "exit"]).to_csv(args.out_root / "e8champ_failed.csv", index=False)
    print(f"[e8champ] DONE elapsed={round(time.time()-t0)}s failures={len(fails)}", flush=True)
    if fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
