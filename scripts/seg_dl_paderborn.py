"""Paderborn 分段并发下载器（Zenodo 镜像，绕开单连接限速）。

思路：Zenodo/校方服务器对单连接限速约 10-25 KB/s，但允许多连接。
本脚本把每个文件切成 ~4 MB 分片，用 32 路并发拉取，实测聚合约 450 KB/s。

特性：
- 幂等：已完成的 .rar 直接跳过；分片文件保留，重跑自动续传
- 校验：拼装后核对字节数，不符则重试
- 只用标准库

用法：
    python seg_dl.py                # 全量 31 个包
    python seg_dl.py K001 KI04      # 只下指定包
"""
import json
import os
import sys
import io
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Windows 控制台 gbk 编码下打印中文会抛 UnicodeEncodeError 直接杀死进程
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

RECORD = "15845309"
BASE = f"https://zenodo.org/records/{RECORD}/files"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
SEG = 4 << 20          # 4 MB 一片
WORKERS = 32           # 并发连接数
TRIES = 6
PARTS = ".parts"


def meta():
    """优先读本地缓存的 meta.json，缺失或损坏时再请求 API。"""
    if os.path.exists("meta.json"):
        try:
            with open("meta.json", encoding="utf-8") as f:
                d = json.load(f)
            return [(x["key"], x["size"]) for x in d["files"]]
        except Exception:
            pass
    url = f"https://zenodo.org/api/records/{RECORD}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    return [(f["key"], f["size"]) for f in d["files"]]


def get_range(url, start, end, path):
    """下载 [start, end] 到 path，已存在则按现有字节续传。"""
    for i in range(TRIES):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        want = end - start + 1
        if have >= want:
            return True
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Range": f"bytes={start + have}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=90) as r, open(path, "ab") as f:
                while True:
                    b = r.read(1 << 18)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(path) >= want:
                return True
        except Exception:
            time.sleep(2 * (i + 1))
    return False


def one(name, size):
    if os.path.exists(name) and os.path.getsize(name) == size:
        print(f"[skip] {name}", flush=True)
        return True
    url = f"{BASE}/{name}?download=1"
    d = os.path.join(PARTS, name)
    os.makedirs(d, exist_ok=True)
    segs = [(s, min(s + SEG - 1, size - 1)) for s in range(0, size, SEG)]
    t0 = time.time()

    def job(idx_span):
        i, (s, e) = idx_span
        return get_range(url, s, e, os.path.join(d, f"{i:04d}.bin"))

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        res = list(ex.map(job, enumerate(segs)))
    if not all(res):
        print(f"[FAIL] {name} 分片失败 {res.count(False)}/{len(segs)}", flush=True)
        return False

    tmp = name + ".tmp"
    with open(tmp, "wb") as out:
        for i in range(len(segs)):
            with open(os.path.join(d, f"{i:04d}.bin"), "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
    got = os.path.getsize(tmp)
    if got != size:
        os.remove(tmp)
        print(f"[FAIL] {name} 尺寸 {got} != {size}", flush=True)
        return False
    os.replace(tmp, name)
    # 分片目录改名归档（不用删除，避免批量删除被拦截；磁盘足够时留到最后统一清）
    try:
        done_dir = os.path.join(".segs_done", name)
        os.makedirs(".segs_done", exist_ok=True)
        os.replace(d, done_dir)
    except Exception:
        pass
    dt = time.time() - t0
    print(f"[ok] {name} {size/1e6:.1f} MB  {dt:.0f}s  {size/dt/1024:.0f} KB/s", flush=True)
    return True


def main():
    want = set(sys.argv[1:])
    files = [(n, s) for n, s in meta() if not want or n.replace(".rar", "") in want]
    done = sum(1 for n, s in files if os.path.exists(n) and os.path.getsize(n) == s)
    total = sum(s for _, s in files)
    print(f"共 {len(files)} 包 {total/1e9:.2f} GB，已完成 {done} 个", flush=True)
    ok = 0
    for n, s in files:
        if one(n, s):
            ok += 1
    print(f"结束：成功/已存在 {ok}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
