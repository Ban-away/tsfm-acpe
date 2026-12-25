"""复现性保障：随机种子、SHA256、配置快照与修复后的线程+进程双锁。"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

_THREAD_LOCKS: Dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def write_env_snapshot(out_path: Path, extra: Dict[str, Any] | None = None) -> None:
    snap: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "numpy": np.__version__,
    }
    if torch.cuda.is_available():
        snap["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if extra:
        snap.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(snap, open(out_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def _get_thread_lock(key: str) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        if key not in _THREAD_LOCKS:
            _THREAD_LOCKS[key] = threading.Lock()
        return _THREAD_LOCKS[key]


@contextmanager
def dual_lock(lock_path: Path):
    """修复原调度器仅用 fcntl.flock 在多线程间不互斥的缺陷：threading.Lock + 跨进程文件锁。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock(str(lock_path.resolve()))
    with tlock:
        fh = open(lock_path, "a+")
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            else:
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            yield
        finally:
            try:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                else:
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                fh.close()
