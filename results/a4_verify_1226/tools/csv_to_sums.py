#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 verify_transfer.py --gen-local 生成的清单 CSV 转成 sha256sum -c 兼容清单。
用法：python csv_to_sums.py --csv manifest.csv --out SHA256SUMS.txt
排除清单自身（SHA256SUMS.txt）。lite 树校验用（含 _核验报告 文本证据）。
"""
import argparse
import csv
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_name = os.path.basename(a.out)
    n = 0
    with open(a.csv, newline="", encoding="utf-8-sig") as f, \
            open(a.out, "w", encoding="utf-8", newline="\n") as g:
        for row in csv.DictReader(f):
            rel = row["relpath"].strip().replace("\\", "/")
            if rel == out_name:
                continue
            g.write(f"{row['sha256']}  {rel}\n")
            n += 1
    print(f"{n} entries -> {a.out}")


if __name__ == "__main__":
    main()
