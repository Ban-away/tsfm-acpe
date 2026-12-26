#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A4验证交付_1226 回传核验：对照远端清单逐文件核验文件数/字节数/SHA256。

用法（本地，纯标准库）：
  python verify_transfer.py --manifest remote_manifest.csv --local-root <本地目录> \
      --report <输出前缀> [--allow-extra]

清单 CSV 列：relpath,bytes,sha256（relpath 用 / 分隔，相对传输根）。
远端清单用 remote_manifest.sh 在服务器生成后回传。
也可 --gen-local <目录> --out local_manifest.csv 生成本地清单供反向比对。

判定：清单内每个文件必须存在、字节数一致、SHA256 一致；
本地多出的文件单独列出（默认不算失败，--strict-extra 时算失败）。
输出：<前缀>.json 与 <前缀>.md；全部通过 exit 0，否则 exit 1。
"""
import argparse
import csv
import hashlib
import json
import os
import sys


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def gen_local(root, out):
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            rows.append({"relpath": rel, "bytes": os.path.getsize(p),
                         "sha256": sha256_file(p)})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["relpath", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print(f"local manifest: {len(rows)} files -> {out}")


def verify(manifest, local_root, report, strict_extra=False):
    expected = {}
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rel = (row.get("relpath") or row.get("path", "")).strip().replace("\\", "/")
            expected[rel] = (int(row["bytes"]), row["sha256"].strip().lower())
    actual = {}
    for dirpath, dirnames, filenames in os.walk(local_root):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, local_root).replace(os.sep, "/")
            actual[rel] = p
    missing, size_mismatch, hash_mismatch, ok = [], [], [], []
    for rel, (nbytes, digest) in sorted(expected.items()):
        p = actual.get(rel)
        if p is None:
            missing.append(rel)
            continue
        if os.path.getsize(p) != nbytes:
            size_mismatch.append({"relpath": rel, "expected": nbytes,
                                  "actual": os.path.getsize(p)})
            continue
        d = sha256_file(p)
        if d != digest:
            hash_mismatch.append({"relpath": rel, "expected": digest, "actual": d})
        else:
            ok.append(rel)
    extra = sorted(set(actual) - set(expected))
    passed = not (missing or size_mismatch or hash_mismatch) and (
        not strict_extra or not extra)
    result = {
        "manifest": os.path.abspath(manifest),
        "local_root": os.path.abspath(local_root),
        "expected_files": len(expected),
        "local_files": len(actual),
        "verified_ok": len(ok),
        "missing": missing,
        "size_mismatch": size_mismatch,
        "hash_mismatch": hash_mismatch,
        "extra_local": extra,
        "strict_extra": strict_extra,
        "passed": passed,
    }
    with open(report + ".json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    lines = ["# 回传核验报告", "",
             f"- 清单：`{result['manifest']}`",
             f"- 本地根：`{result['local_root']}`",
             f"- 清单文件数 {len(expected)} / 本地文件数 {len(actual)} / 逐文件SHA256通过 {len(ok)}",
             f"- 缺失 {len(missing)} · 字节不符 {len(size_mismatch)} · 哈希不符 {len(hash_mismatch)} · 本地多出 {len(extra)}",
             f"- 结论：{'PASS' if passed else 'FAIL'}", ""]
    for title, items in (("缺失", missing), ("本地多出", extra)):
        if items:
            lines.append(f"## {title}")
            lines += [f"- {x}" for x in items]
            lines.append("")
    for title, items in (("字节不符", size_mismatch), ("哈希不符", hash_mismatch)):
        if items:
            lines.append(f"## {title}")
            lines += [f"- {json.dumps(x, ensure_ascii=False)}" for x in items]
            lines.append("")
    with open(report + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"expected={len(expected)} local={len(actual)} ok={len(ok)} "
          f"missing={len(missing)} size={len(size_mismatch)} hash={len(hash_mismatch)} "
          f"extra={len(extra)} -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--local-root")
    ap.add_argument("--report")
    ap.add_argument("--strict-extra", action="store_true")
    ap.add_argument("--gen-local")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.gen_local:
        gen_local(a.gen_local, a.out or "local_manifest.csv")
        return 0
    if not (a.manifest and a.local_root and a.report):
        ap.error("--manifest/--local-root/--report 必填（或用 --gen-local）")
    return verify(a.manifest, a.local_root, a.report, a.strict_extra)


if __name__ == "__main__":
    sys.exit(main())
