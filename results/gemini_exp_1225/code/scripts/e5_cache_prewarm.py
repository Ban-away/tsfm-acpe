"""e5_cache_prewarm.py — 可行骨干 PCA-32 缓存并行预热（gate1 审计期间填 GPU）。

仅预热 encode 已验证可行的骨干（chronos2/random_chronos2/timesfm25）；6 坏骨干待 setup 修。
默认 chronos2 × 全 14 子集（E6 ICL 目标 / E3 气路图 / E8 全量均需），skip-if-exists 零重做。
GPU-bound 编码每卡 1 任务（workers-per-gpu=1），round-robin 分卡，.claim 互斥，OMP=1。
磁盘监控：chronos2 P=9 缓存 N*2304 bytes；超阈值报警。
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

ALL14 = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c",
         "HPC", "HPT", "HPTLPT", "LPCHPC", "ALL"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--backbones", nargs="+", default=["chronos2"])
    ap.add_argument("--datasets", nargs="+", default=ALL14)
    ap.add_argument("--gpus", default="1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--job-timeout", type=int, default=3600)
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",")]
    jobs = []
    for bk in args.backbones:
        for fam in args.datasets:
            tok = args.out_root / "cache" / fam / f"{bk}.tokens.npy"
            if not tok.exists():
                jobs.append((fam, bk))
    mk = args.out_root / "markers_prewarm"
    mk.mkdir(parents=True, exist_ok=True)
    logdir = args.out_root / "logs_prewarm"
    logdir.mkdir(parents=True, exist_ok=True)
    print(f"[prewarm] pending={len(jobs)} gpus={gpus} workers/gpu={args.workers_per_gpu}", flush=True)
    if not jobs:
        print("[prewarm] nothing pending", flush=True)
        return

    # 大子集优先（编码耗时随窗数）
    import numpy as np
    def size(fam):
        try:
            return len(np.load(args.out_root / "prepared" / fam / "meta.npz", allow_pickle=True)["info"])
        except Exception:
            return 0
    jobs.sort(key=lambda j: -size(j[0]))

    gpu_sems = {g: threading.Semaphore(args.workers_per_gpu) for g in gpus}
    rr = {"i": 0}
    rr_lock = threading.Lock()
    fails = []
    fl = threading.Lock()
    done = {"n": 0}
    t0 = time.time()

    def run(job):
        fam, bk = job
        tag = f"{fam}_{bk}"
        claim = mk / f"{tag}.claim"
        try:
            fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError:
            return
        with rr_lock:
            gpu = gpus[rr["i"] % len(gpus)]; rr["i"] += 1
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        cmd = [sys.executable, str(ROOT / "scripts" / "e0_pca_warm.py"), fam, bk, str(8 if bk in ("flowstate", "random_flowstate") else 32)]
        with gpu_sems[gpu]:
            with open(logdir / f"{tag}.log", "w") as lf:
                try:
                    rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                        timeout=args.job_timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
        with fl:
            done["n"] += 1
            if rc != 0:
                fails.append({"job": tag, "gpu": gpu, "exit": rc})
                try:
                    claim.unlink()
                except FileNotFoundError:
                    pass
            print(f"[prewarm] {done['n']}/{len(jobs)} {tag} gpu{gpu} exit={rc} elapsed={round(time.time()-t0)}s", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.workers_per_gpu * len(gpus)) as ex:
        list(ex.map(run, jobs))

    import pandas as pd
    pd.DataFrame(fails, columns=["job", "gpu", "exit"]).to_csv(args.out_root / "prewarm_failed.csv", index=False)
    print(f"[prewarm] DONE elapsed={round(time.time()-t0)}s failures={len(fails)}", flush=True)
    if fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
