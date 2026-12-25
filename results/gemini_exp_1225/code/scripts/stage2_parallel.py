"""stage2_parallel.py — E5 高并发单跑编排器（5卡×6=30并发，小头CPU-bound）。

job=(fam, kind, budget, seed)，kind=骨干名 或 lagMLP/pureSSM 对照。
skip-if-exists 零重做 + 断点续跑；6坏骨干待setup修好后扩 --kinds 重跑自动补齐。
每进程OMP/MKL/OPENBLAS=1，num_workers=0确定性不变；每跑.claim互斥；大子集优先。
完成调用 e5_merge 重建汇总。可扩展 --experiments 复用 E6/E3/E7（后续）。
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAM_SIZE = {"HPTLPT": 5, "HPC": 4, "ALL": 4, "DS04": 2, "DS02": 1}
DEFAULT_BUDGETS = ["frac001", "frac005", "frac010", "frac025", "frac100", "flt1", "flt2", "flt5"]


def build_jobs(out_root, datasets, kinds, budgets, seeds):
    d = out_root / "e5_tsfm_zoo"
    jobs = []
    for fam in datasets:
        for kind in kinds:
            for btag in budgets:
                method = f"{kind}__{btag}"
                for s in seeds:
                    if not (d / f"{fam}.{method}_s{s}.unit.csv").exists():
                        jobs.append((fam, kind, btag, s, method))
    jobs.sort(key=lambda j: (-FAM_SIZE.get(j[0], 0), j[1], j[2], j[3]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "HPC", "HPTLPT"])
    ap.add_argument("--kinds", nargs="+", default=["lagMLP", "pureSSM", "chronos2", "random_chronos2", "timesfm25"])
    ap.add_argument("--budgets", nargs="+", default=DEFAULT_BUDGETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=6)
    ap.add_argument("--job-timeout", type=int, default=5400)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",")]
    mk0 = args.out_root / "markers_stage2"
    mk0.mkdir(parents=True, exist_ok=True)
    orch = mk0 / "e5_parallel.claim"
    try:
        fd = os.open(str(orch), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
    except FileExistsError:
        print("[e5parallel] already claimed", flush=True); return
    jobs = build_jobs(args.out_root, args.datasets, args.kinds, args.budgets, args.seeds)
    mk = mk0 / "jobs"; mk.mkdir(parents=True, exist_ok=True)
    logdir = args.out_root / "logs_stage2" / "jobs"; logdir.mkdir(parents=True, exist_ok=True)
    print(f"[e5parallel] pending={len(jobs)} kinds={args.kinds} gpus={gpus} workers/gpu={args.workers_per_gpu} total={args.workers_per_gpu*len(gpus)}", flush=True)

    def merge():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "e5_merge.py"),
                        "--out-root", str(args.out_root), "--datasets", *args.datasets, "--seeds", *[str(s) for s in args.seeds]])

    if not jobs:
        print("[e5parallel] nothing pending", flush=True)
        if not args.no_merge:
            merge()
        return

    gpu_sems = {g: threading.Semaphore(args.workers_per_gpu) for g in gpus}
    rr = {"i": 0}; rr_lock = threading.Lock()
    fails = []; fl = threading.Lock(); done = {"n": 0}; t0 = time.time()

    def run(job):
        fam, kind, btag, seed, method = job
        jtag = f"{fam}_{method}_s{seed}"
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
        cmd = [sys.executable, str(ROOT / "scripts" / "07_run_e5_tsfm_zoo_and_fewshot.py"),
               "--datasets", fam, "--only-backbone", kind, "--only-budget", btag, "--only-seed", str(seed),
               "--out-root", str(args.out_root), "--models-root", str(args.models_root),
               "--seeds", str(seed), "--partial-tag", jtag]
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
            if done["n"] % 10 == 0 or rc != 0:
                print(f"[e5parallel] {done['n']}/{len(jobs)} {jtag} gpu{gpu} exit={rc} elapsed={round(time.time()-t0)}s", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.workers_per_gpu * len(gpus)) as ex:
        list(ex.map(run, jobs))

    import pandas as pd
    pd.DataFrame(fails, columns=["job", "gpu", "exit"]).to_csv(args.out_root / "e5_parallel_failed.csv", index=False)
    print(f"[e5parallel] DONE elapsed={round(time.time()-t0)}s failures={len(fails)}", flush=True)
    if not args.no_merge:
        merge()
    if fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
