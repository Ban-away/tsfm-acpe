# -*- coding: utf-8 -*-
"""周报生成（执行计划 §八）：从 results/EXPERIMENTS.md 账本聚合本周 run → markdown 周报素材。

用法：python scripts/weekly_digest.py [--days 7] [--ledger results/EXPERIMENTS.md]
"""
import argparse
import re
from datetime import date, timedelta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--ledger", default="results/EXPERIMENTS.md")
    a = ap.parse_args()
    cutoff = date.today() - timedelta(days=a.days)

    rows = []
    with open(a.ledger, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("|") or line.startswith("|--") or "run_id" in line:
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 7:
                continue
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})", cells[1])
            if not m:
                continue
            d = date(*map(int, m.groups()))
            if d >= cutoff:
                rows.append(cells)

    n_pass = sum(1 for r in rows if "PASS" in r[6])
    print(f"# 周报素材（近 {a.days} 天，截至 {date.today()}）\n")
    print(f"- 本周 run 数：{len(rows)}（PASS {n_pass} / 其他 {len(rows) - n_pass}）\n")
    print("| run_id | 日期 | commit | 门 | 判定 |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[5]} | {r[6]} |")
    print("\n> 明细见账本与 results/<run_id>/report.md；未过门 run 须有对应 ADR。")


if __name__ == "__main__":
    main()
