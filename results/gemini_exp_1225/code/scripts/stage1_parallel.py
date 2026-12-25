"""stage1_parallel.py — Stage1 (E1/E2/E4) 高并发单跑编排器。

把剩余 (fam, arm, seed) 拆成独立子进程并发执行，充分利用闲置 CPU 核（小头模型
CPU-bound，GPU 共享）。已完成跑凭 unit.csv 存在自动跳过（零重做）。约束：
  - num_workers=0 确定性 loader 不变（仅多进程并发，不改训练协议/种子）；
  - 每进程 OMP/MKL/OPENBLAS=1 防争抢；
  - 每 GPU 并发上限 workers-per-gpu（小头共享卡）；
  - 每跑 .claim 互斥防重复（重启安全）；
  - 大子集优先（LPT 调度缩短 makespan）。
全部完成后调用 stage1_merge.py 重建汇总 + E4 趋势/机龄评估 + 发散核查。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAM_SIZE = {"HPTLPT": 4, "HPC": 3, "DS04": 2, "DS02": 1}  # 大子集优先


def build_jobs(out_root: Path, datasets, seeds, experiments):
    jobs = []
    if "e1" in experiments:
        m = importlib.import_module("scripts.03_run_e1_attention_physics")
        d = out_root / "e1_attention_physics"
        for fam in datasets:
            for arm in m.ABLATION_ARMS:
                for s in seeds:
                    if not (d / f"{fam}.{arm}_s{s}.unit.csv").exists():
                        jobs.append(("e1", "03_run_e1_attention_physics.py", fam, arm, s, arm))
    if "e2" in experiments:
        m = importlib.import_module("scripts.04_run_e2_slow_fast_ssm")
        d = out_root / "e2_slow_fast"
        for fam in datasets:
            for arm, cfg in m.ARMS.items():
                mt = m._method_tag(arm, cfg, "chronos2")
                for s in seeds:
                    if not (d / f"{fam}.{mt}_s{s}.unit.csv").exists():
                        jobs.append(("e2", "04_run_e2_slow_fast_ssm.py", fam, arm, s, mt))
    if "e4" in experiments:
        m = importlib.import_module("scripts.06_run_e4_hetero_and_trend")
        d = out_root / "e4_hetero_trend"
        for fam in datasets:
            for v in m.VARIANTS:
                for s in seeds:
                    if not (d / f"{fam}.{v}_s{s}.unit.csv").exists():
                        jobs.append(("e4", "06_run_e4_hetero_and_trend.py", fam, v, s, v))
    # 大子集优先，其次实验轮转，均衡 GPU
    jobs.sort(key=lambda j: (-FAM_SIZE.get(j[2], 0), j[0], j[3], j[4]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "HPC", "HPTLPT"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=5)
    ap.add_argument("--experiments", default="e1,e2,e4")
    ap.add_argument("--job-timeout", type=int, default=5400)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",")]
    experiments = [e.strip() for e in args.experiments.split(",")]
    mk0 = args.out_root / "markers_stage1"
    mk0.mkdir(parents=True, exist_ok=True)
    orch_claim = mk0 / "stage1_parallel.claim"
    try:
        fd = os.open(str(orch_claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        print("[parallel] orchestrator already claimed, exit", flush=True)
        return
    jobs = build_jobs(args.out_root, args.datasets, args.seeds, experiments)
    mk = args.out_root / "markers_stage1" / "jobs"
    mk.mkdir(parents=True, exist_ok=True)
    logdir = args.out_root / "logs_stage1" / "jobs"
    logdir.mkdir(parents=True, exist_ok=True)
    print(f"[parallel] pending jobs={len(jobs)} gpus={gpus} workers/gpu={args.workers_per_gpu} "
          f"total_workers={args.workers_per_gpu * len(gpus)}", flush=True)
    if not jobs:
        print("[parallel] nothing pending", flush=True)
        if not args.no_merge:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "stage1_merge.py"),
                            "--out-root", str(args.out_root), "--datasets", *args.datasets,
                            "--seeds", *[str(s) for s in args.seeds]])
        return

    gpu_sems = {g: threading.Semaphore(args.workers_per_gpu) for g in gpus}
    gpu_rr = {"i": 0}
    rr_lock = threading.Lock()
    failures = []
    fail_lock = threading.Lock()
    done_count = {"n": 0}
    t0 = time.time()

    def run_job(job):
        exp, script, fam, arm, seed, method = job
        jtag = f"{exp}_{fam}_{method}_s{seed}"
        claim = mk / f"{jtag}.claim"
        try:
            fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
        except FileExistsError:
            return ("skipped_claim", jtag)
        with rr_lock:
            gpu = gpus[gpu_rr["i"] % len(gpus)]
            gpu_rr["i"] += 1
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        cmd = [sys.executable, str(ROOT / "scripts" / script),
               "--datasets", fam, "--only-arm", arm, "--only-seed", str(seed),
               "--out-root", str(args.out_root), "--models-root", str(args.models_root),
               "--seeds", str(seed), "--partial-tag", jtag]
        logf = logdir / f"{jtag}.log"
        with gpu_sems[gpu]:
            with open(logf, "w") as lf:
                try:
                    rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                        timeout=args.job_timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
        with fail_lock:
            done_count["n"] += 1
            if rc != 0:
                failures.append({"job": jtag, "gpu": gpu, "exit": rc, "log": str(logf)})
                try:
                    claim.unlink()  # 失败释放claim，重启可重试
                except FileNotFoundError:
                    pass
            if done_count["n"] % 5 == 0 or rc != 0:
                print(f"[parallel] {done_count['n']}/{len(jobs)} {jtag} gpu{gpu} exit={rc} "
                      f"elapsed={round(time.time()-t0)}s", flush=True)
        return (rc, jtag)

    with cf.ThreadPoolExecutor(max_workers=args.workers_per_gpu * len(gpus)) as ex:
        list(ex.map(run_job, jobs))

    import pandas as pd
    pd.DataFrame(failures, columns=["job", "gpu", "exit", "log"]).to_csv(
        args.out_root / "stage1_parallel_failed.csv", index=False)
    print(f"[parallel] ALL DONE elapsed={round(time.time()-t0)}s failures={len(failures)}", flush=True)
    if not args.no_merge:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "stage1_merge.py"),
                        "--out-root", str(args.out_root), "--datasets", *args.datasets,
                        "--seeds", *[str(s) for s in args.seeds]])
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
