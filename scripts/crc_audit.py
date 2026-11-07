# -*- coding: utf-8 -*-
"""CRC-32 数据审计（复现 crc_audit.json 的生成逻辑；E01/服务器数据核验用）。

用法：python scripts/crc_audit.py <数据目录> [--manifest 已有crc_audit.json] [--out 输出.json]
输出：逐文件 CRC-32 + 大小；若给 manifest 则逐文件比对并给出 PASS/FAIL 汇总。
"""
import argparse
import binascii
import hashlib
import json
import os
import sys

CHUNK = 1 << 22  # 4MB


def crc32_of(path):
    crc = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            crc = binascii.crc32(b, crc)
    return format(crc & 0xFFFFFFFF, "08x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ext", default=".h5")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    man = {}
    if a.manifest and os.path.exists(a.manifest):
        with open(a.manifest, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):  # crc_audit.json 列表格式
            man = {it["file"]: it for it in raw if isinstance(it, dict) and "file" in it}
        else:
            man = raw

    result, all_ok = {}, True
    for root, _, files in os.walk(a.dir):
        for fn in sorted(files):
            if not fn.lower().endswith(a.ext):
                continue
            p = os.path.join(root, fn)
            crc = crc32_of(p)
            size = os.path.getsize(p)
            ref = man.get(fn) or man.get(p)
            ok = None
            if ref:
                ref_crc = (ref.get("official_crc") or ref.get("crc32") or ref.get("local_crc")) \
                    if isinstance(ref, dict) else ref
                ok = (str(ref_crc).lower() == crc.lower())
                all_ok &= ok
            result[fn] = dict(crc32=crc, size=size, match=ok)
            print(f"{fn}: crc32={crc} size={size}" + ("" if ok is None else f" match={'PASS' if ok else 'FAIL'}"))
    out = a.out or os.path.join(a.dir, "crc_audit_run.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"\n审计写出: {out} | 总结: {'ALL PASS' if all_ok else 'FAIL 存在'}")
    sys.exit(0 if all_ok else 2)


if __name__ == "__main__":
    main()
