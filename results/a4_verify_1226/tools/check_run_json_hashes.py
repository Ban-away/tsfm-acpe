#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立复核：run.json 内嵌 sha256（runner 自记录）↔ 回传本地 runs 实物哈希。"""
import argparse
import glob
import hashlib
import json
import os


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n_ok = n_bad = 0
    bad = []
    for jp in sorted(glob.glob(os.path.join(a.runs, "*.run.json"))):
        with open(jp, encoding="utf-8") as f:
            d = json.load(f)
        for name, want in d["sha256"].items():
            p = os.path.join(a.runs, name)
            got = sha256_file(p) if os.path.exists(p) else None
            if got == want:
                n_ok += 1
            else:
                n_bad += 1
                bad.append({"file": name, "expected": want, "actual": got})
    summary = {"num_checked": n_ok + n_bad, "ok": n_ok, "bad": n_bad,
               "all_ok": n_bad == 0, "bad_items": bad}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("num_checked", "ok", "bad", "all_ok")}))


if __name__ == "__main__":
    main()
