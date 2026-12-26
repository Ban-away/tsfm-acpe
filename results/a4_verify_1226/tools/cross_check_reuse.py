#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复用残差三方对账：远端源SHA（reuse.json）↔本地原归档原件SHA ↔ 回传副本SHA。

用法：python cross_check_reuse.py --reused <04_逐种子权重与残差/reused> \
    --orig-root <Gemini方案改造_20261225/results> --out reuse_cross_check.json
原归档只读：仅读取与哈希，不写任何原件。
"""
import argparse
import glob
import hashlib
import json
import os

SRC_MAP = {
    "/root/autodl-tmp/gemini_exp_1225/e1_attention_physics/": "E1_attention_physics/",
    "/root/autodl-tmp/gemini_exp_1225/e2_slow_fast/": "E2_slow_fast/",
    "/root/autodl-tmp/gemini_exp_1225/e8_champions/": "E8_final/e8_champions/",
}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reused", required=True)
    ap.add_argument("--orig-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    results, n_fail = [], 0
    for jp in sorted(glob.glob(os.path.join(a.reused, "*.reuse.json"))):
        with open(jp, encoding="utf-8") as f:
            meta = json.load(f)
        rec = {"tag": meta["tag"], "source": meta["source"]}
        src = meta["source"].replace("\\", "/")
        local_orig = None
        for prefix, repl in SRC_MAP.items():
            if src.startswith(prefix):
                local_orig = os.path.join(a.orig_root, repl + src[len(prefix):])
                break
        rec["local_original"] = local_orig
        checks = {}
        if local_orig and os.path.exists(local_orig):
            d = sha256_file(local_orig)
            checks["orig_matches_source_sha"] = d == meta["source_sha256"]
            rec["orig_sha256"] = d
        else:
            checks["orig_matches_source_sha"] = False
            rec["orig_missing"] = True
        for name, want in meta["dst_sha256"].items():
            p = os.path.join(a.reused, name)
            if os.path.exists(p):
                checks[f"copy:{name}"] = sha256_file(p) == want
            else:
                checks[f"copy:{name}"] = False
        rec["checks"] = checks
        rec["all_ok"] = all(checks.values())
        if not rec["all_ok"]:
            n_fail += 1
        results.append(rec)
    summary = {"num_reuse": len(results), "num_fail": n_fail, "all_ok": n_fail == 0}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "items": results}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
