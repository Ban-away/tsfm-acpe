#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 runs/*.run.json 提取训练元数据汇总（03_逐轮损失/a4_run_meta.csv）。
派生件：数值逐字来自 run.json，无新造数值。逐轮损失曲线未由共享训练函数
train_generic_head 持久化（仅 best_epoch/best_val），缺失原因见交付报告。
"""
import argparse
import csv
import glob
import json
import os

FIELDS = ["tag", "fam", "arm", "seed", "backbone", "random_init_seed", "pca_dim",
          "best_epoch", "best_val", "diverged", "n_params",
          "seed_before_model_init", "cuda_visible_devices"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for jp in sorted(glob.glob(os.path.join(a.runs, "*.run.json"))):
        with open(jp, encoding="utf-8") as f:
            d = json.load(f)
        m = d["meta"]
        row = {"tag": d["tag"]}
        for k in FIELDS[1:]:
            row[k] = m.get(k)
        rows.append(row)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {a.out}")


if __name__ == "__main__":
    main()
