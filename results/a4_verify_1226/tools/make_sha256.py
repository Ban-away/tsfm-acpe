#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""定稿时再生顶层 SHA256SUMS.txt 与 00_manifest/MANIFEST_large_files.csv。

用法：python make_sha256.py --root <归档根>
- SHA256SUMS.txt：sha256sum -c 兼容格式（`<sha256>  <relpath>`，/ 分隔），
  排除自身与 _核验报告/（核验报告在清单生成后追加，避免自指）。
- MANIFEST_large_files.csv：.npy/.npz/.pt/.pth/.bin/.h5/.pkl 大二进制清单。
原始证据不覆盖：若目标文件已存在，先改名为 *.bak_<时间戳> 留痕再写新件。
"""
import argparse
import csv
import hashlib
import os
import time

BIG_EXT = {".npy", ".npz", ".pt", ".pth", ".bin", ".h5", ".pkl"}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def backup_if_exists(path):
    if os.path.exists(path):
        bak = path + ".bak_" + time.strftime("%Y%m%d%H%M%S")
        os.replace(path, bak)
        print(f"kept old file as {bak}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--skip-large-manifest", action="store_true",
                    help="lite 树用：只再生 SHA256SUMS.txt，不写大文件清单")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    rows, big = [], []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        if rel_dir == "_核验报告":
            dirnames[:] = []
            continue
        for name in sorted(filenames):
            if rel_dir == "." and name == "SHA256SUMS.txt":
                continue
            if ".bak_" in name:
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            digest = sha256_file(p)
            size = os.path.getsize(p)
            rows.append((digest, rel))
            if os.path.splitext(name)[1].lower() in BIG_EXT:
                big.append({"relpath": rel, "bytes": size, "sha256": digest})
    sums = os.path.join(root, "SHA256SUMS.txt")
    backup_if_exists(sums)
    with open(sums, "w", encoding="utf-8", newline="\n") as f:
        for digest, rel in rows:
            f.write(f"{digest}  {rel}\n")
    if a.skip_large_manifest:
        print(f"SHA256SUMS.txt: {len(rows)} files (large manifest skipped)")
        return
    mf = os.path.join(root, "00_manifest", "MANIFEST_large_files.csv")
    backup_if_exists(mf)
    with open(mf, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["relpath", "bytes", "sha256"])
        w.writeheader()
        w.writerows(big)
    print(f"SHA256SUMS.txt: {len(rows)} files; MANIFEST_large_files.csv: {len(big)} binaries")


if __name__ == "__main__":
    main()
