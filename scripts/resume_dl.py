# -*- coding: utf-8 -*-
"""断点续传下载器（Range 续传 + 字节校验 + 重试 + 并发 + 幂等 + 日志）

用法:
    python resume_dl.py <清单.tsv> <输出目录> [并发数]
清单每行: URL<TAB>文件名[<TAB>预期字节数]

特性（修复 robust_dl.py 的缺陷）:
  - 已存在且大小符合 -> 跳过（幂等）
  - 存在 .part -> 用 Range: bytes=<已有>- 续传，不重下
  - 服务端不支持 Range（返回 200 而非 206）-> 自动回退为整文件重下
  - 大小不符 -> 删除重下，绝不把半截文件当完整文件
  - 逐条写日志到 <输出目录>/_dl.log
"""
import os
import sys
import io
import time
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

# Windows 控制台默认 gbk，打印中文/带 BOM 的文件名会抛 UnicodeEncodeError 直接杀死进程
# （这是此前三个后台下载任务无汇总行即退出的根因）
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")
LOCK = threading.Lock()
STAT = {"ok": 0, "skip": 0, "fail": 0, "resumed": 0, "bytes": 0}


def log(msg, outdir):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with LOCK:
        print(line, flush=True)
        try:
            with open(os.path.join(outdir, "_dl.log"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def is_zero_stub(path, probe=4096):
    """判断 .part 是否为"零填充桩"（旧下载器失败残留）。
    这类文件续传后会得到"总长度正确但头部全是 0x00"的损坏文件，
    能骗过字节数校验 —— CWRU 曾因此产生 9 个不可用 .mat（见 数据集索引.md §3.5）。
    返回 True 表示应删除重下，不得续传。"""
    try:
        with open(path, "rb") as f:
            head = f.read(probe)
        if not head:
            return True
        # 头部全 0，或既无内容又无正常文件头特征 -> 视为桩
        if head.count(0) == len(head):
            return True
        return False
    except OSError:
        return True


def fetch(url, outdir, name, expect=None, tries=6):
    dest = os.path.join(outdir, name)
    part = dest + ".part"

    # 幂等：已完成
    if os.path.exists(dest):
        if expect is None or os.path.getsize(dest) == expect:
            with LOCK:
                STAT["skip"] += 1
            return True
        log(f"[大小不符,重下] {name} 实{os.path.getsize(dest)} 应{expect}", outdir)
        os.remove(dest)

    # 零填充桩检测：不得在其上续传
    if os.path.exists(part) and is_zero_stub(part):
        log(f"[检测到零填充桩,删除重下] {name} ({os.path.getsize(part)/1e6:.2f} MB 全 0x00)", outdir)
        os.remove(part)

    for i in range(tries):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if expect is not None and have >= expect:
                os.replace(part, dest)
                with LOCK:
                    STAT["ok"] += 1
                log(f"[续传即完成] {name}", outdir)
                return True

            headers = {"User-Agent": UA}
            mode = "wb"
            if have > 0:
                headers["Range"] = f"bytes={have}-"
                mode = "ab"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as r, open(part, mode) as f:
                code = r.getcode()
                if have > 0 and code == 200:
                    # 服务端忽略 Range，从头给 -> 必须截断重写
                    log(f"[不支持Range,重下] {name}", outdir)
                    f.close()
                    os.remove(part)
                    have = 0
                    req2 = urllib.request.Request(url, headers={"User-Agent": UA})
                    r2 = urllib.request.urlopen(req2, timeout=180)
                    f = open(part, "wb")
                    while True:
                        chunk = r2.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        with LOCK:
                            STAT["bytes"] += len(chunk)
                    f.close()
                    r2.close()
                else:
                    if have > 0:
                        with LOCK:
                            STAT["resumed"] += 1
                        log(f"[续传 {have/1e6:.1f}MB起] {name}", outdir)
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        with LOCK:
                            STAT["bytes"] += len(chunk)

            got = os.path.getsize(part)
            if expect is not None and got != expect:
                raise IOError(f"size {got} != expect {expect}")
            os.replace(part, dest)
            with LOCK:
                STAT["ok"] += 1
            log(f"[ok] {name} {got/1e6:.2f} MB", outdir)
            return True
        except Exception as e:
            cur = os.path.getsize(part) if os.path.exists(part) else 0
            log(f"[retry {i+1}/{tries}] {name}: {type(e).__name__} {str(e)[:80]} (已存 {cur/1e6:.1f}MB, 保留续传)", outdir)
            time.sleep(2 * (i + 1))

    with LOCK:
        STAT["fail"] += 1
    log(f"[FAIL] {name}", outdir)
    return False


def main():
    listpath, outdir = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    os.makedirs(outdir, exist_ok=True)
    rows = []
    with open(listpath, encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n").lstrip("\ufeff")
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 2:
                continue
            url, name = p[0].strip(), p[1].strip()
            expect = int(p[2]) if len(p) > 2 and p[2].strip().isdigit() else None
            rows.append((url, name, expect))
    log(f"=== 启动: {len(rows)} 个文件, 并发 {workers}, 输出 {outdir} ===", outdir)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda r: fetch(r[0], outdir, r[1], r[2]), rows))
    dt = time.time() - t0
    log(f"=== 完成: ok={STAT['ok']} skip={STAT['skip']} resumed={STAT['resumed']} "
        f"fail={STAT['fail']} 下载 {STAT['bytes']/1e6:.1f} MB 用时 {dt/60:.1f} 分钟 "
        f"均速 {STAT['bytes']/1e3/max(dt,1):.1f} KB/s ===", outdir)


if __name__ == "__main__":
    main()
