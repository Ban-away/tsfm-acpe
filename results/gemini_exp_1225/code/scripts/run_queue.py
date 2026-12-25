"""run_queue.py — 线程+进程双锁安全多卡调度器（修复原 fcntl 线程不互斥缺陷）。

jobs.jsonl 每行格式：{"id": "e2_DS02", "cmd": ["python", "scripts/04_run_e2_slow_fast_ssm.py", "--datasets", "DS02"]}
自动注入 CUDA_VISIBLE_DEVICES，记录 stdout/stderr 日志与 failed_tasks.csv（失败绝不静默丢弃）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.reproducibility import dual_lock


def worker(gpu_id: str, job_q: "queue.Queue[dict]", log_dir: Path, done_file: Path, fail_csv: Path) -> None:
    while True:
        try:
            job = job_q.get_nowait()
        except queue.Empty:
            return
        jid = job["id"]
        cmd = job["cmd"]
        log_path = log_dir / f"{jid}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        with dual_lock(done_file.with_suffix(".lock")):
            if proc.returncode == 0:
                with open(done_file, "a", encoding="utf-8") as df:
                    df.write(f"{jid}\t{gpu_id}\t{dt:.1f}s\n")
                print(f"[DONE] {jid} (GPU {gpu_id}, {dt:.1f}s)", flush=True)
            else:
                exists = fail_csv.exists()
                with open(fail_csv, "a", newline="", encoding="utf-8") as ff:
                    w = csv.writer(ff)
                    if not exists:
                        w.writerow(["id", "gpu", "rc", "seconds", "log"])
                    w.writerow([jid, gpu_id, proc.returncode, f"{dt:.1f}", str(log_path)])
                print(f"[FAIL] {jid} rc={proc.returncode} (GPU {gpu_id}) -> {log_path}", flush=True)
        job_q.task_done()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--jobs-file", type=Path, required=True)
    ap.add_argument("--log-dir", type=Path, required=True)
    args = ap.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    done_file = args.log_dir / "completed.tsv"
    fail_csv = args.log_dir / "failed_tasks.csv"
    done_ids = set()
    if done_file.exists():
        for line in done_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(line.split("\t")[0])

    jq: "queue.Queue[dict]" = queue.Queue()
    for line in args.jobs_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        if job["id"] not in done_ids:
            jq.put(job)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    threads = [threading.Thread(target=worker, args=(g, jq, args.log_dir, done_file, fail_csv)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("队列执行完毕。")


if __name__ == "__main__":
    main()
