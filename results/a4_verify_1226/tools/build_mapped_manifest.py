#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把远端清单（relpath,bytes,sha256）按归档映射规则转成本地预期清单。

用法：python build_mapped_manifest.py --remote remote_manifest.csv \
    --out expected_local_manifest.csv --remote-only ../00_manifest/MANIFEST_remote_only.csv \
    [--exclude-report excluded.json]
映射：runs/reused→04；logs/markers/orchestrate报告→02；脚本/配置/launch→01；
a4_units→05；failed→06；summary/compare/nparams→07；checklist/cache_status→00；
auditor_cpu/→01_配置与代码快照/auditor_cpu（auditor 完成后远端工作目录忠实快照）。
cache/ 为可再生资产仅入 MANIFEST_remote_only；__pycache__/ 排除并留痕。
"""
import argparse
import csv
import json
import os

DIR_MAP = {"runs": "04_逐种子权重与残差/runs",
           "reused": "04_逐种子权重与残差/reused",
           "logs": "02_原始日志/logs",
           "markers": "02_原始日志/markers",
           "auditor_cpu": "01_配置与代码快照/auditor_cpu"}
FILE_MAP = {
    "orchestrate_report.json": "02_原始日志",
    "vm_orchestrate_report.json": "02_原始日志",
    "a4_verify.py": "01_配置与代码快照",
    "a4_verify_vm.py": "01_配置与代码快照",
    "smoke_vm.py": "01_配置与代码快照",
    "config.json": "01_配置与代码快照",
    "config_vm.json": "01_配置与代码快照",
    "env_snapshot.json": "01_配置与代码快照",
    "launch.sh": "01_配置与代码快照",
    "launch_vm.sh": "01_配置与代码快照",
    "launch_vm_idle.sh": "01_配置与代码快照",
    "a4_units.csv": "05_分机组指标",
    "a4_parallel_failed.csv": "06_失败记录",
    "vm_parallel_failed.csv": "06_失败记录",
    "a4_summary.csv": "07_主对比表",
    "a4_compare.csv": "07_主对比表",
    "a4_nparams.csv": "07_主对比表",
    "a4_checklist.csv": "00_manifest",
    "a4_checklist_summary.json": "00_manifest",
    "cache_status.json": "00_manifest",
}
REMOTE_ONLY_PREFIX = {"cache": "可再生随机骨干特征缓存，仅SHA256清单不传输（沿用gemini_exp_1225归档先例）"}
EXCLUDE_PREFIX = {"__pycache__": "字节码缓存，按归档惯例排除"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--remote-only", required=True)
    ap.add_argument("--exclude-report")
    a = ap.parse_args()
    mapped, remote_only, excluded, unmapped = [], [], [], []
    with open(a.remote, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rel = row["relpath"].strip().replace("\\", "/")
            top = rel.split("/", 1)[0]
            if top in EXCLUDE_PREFIX and (top != rel or rel.startswith(top + "/")):
                excluded.append({"relpath": rel, "reason": EXCLUDE_PREFIX[top]})
                continue
            if top in REMOTE_ONLY_PREFIX and rel.startswith(top + "/"):
                remote_only.append({"relpath": rel, "bytes": row["bytes"],
                                    "sha256": row["sha256"],
                                    "note": REMOTE_ONLY_PREFIX[top]})
                continue
            if top in DIR_MAP and rel.startswith(top + "/"):
                new = DIR_MAP[top] + rel[len(top):]
            elif rel in FILE_MAP:
                new = FILE_MAP[rel] + "/" + rel
            else:
                unmapped.append(rel)
                continue
            mapped.append({"relpath": new, "bytes": row["bytes"], "sha256": row["sha256"]})
    for path, rows, fields in (
        (a.out, mapped, ["relpath", "bytes", "sha256"]),
        (a.remote_only, remote_only, ["relpath", "bytes", "sha256", "note"]),
    ):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    if a.exclude_report:
        with open(a.exclude_report, "w", encoding="utf-8") as f:
            json.dump({"excluded": excluded, "unmapped": unmapped}, f,
                      ensure_ascii=False, indent=2)
    print(f"mapped={len(mapped)} remote_only={len(remote_only)} "
          f"excluded={len(excluded)} unmapped={len(unmapped)}")
    if unmapped:
        print("UNMAPPED:", unmapped)


if __name__ == "__main__":
    main()
