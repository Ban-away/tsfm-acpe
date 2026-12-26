#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在服务器运行（需 torch）：关键权重加载核验。

用法：python remote_weight_check.py --weights-dir /root/autodl-tmp/a4_verify_1226/<weights> \
    [--pattern '*.pt'] [--out weight_load_check.json]
对每个权重文件 torch.load(map_location='cpu')：
- 记录顶层类型/键数、张量数、参数总量、非有限张量数、NaN/Inf 明细（截断）、
  state_dict 前 8 键形状摘要、文件字节数与 SHA256。
只读核验，不写权重。输出 JSON 回传本地 _核验报告/ 归档。
"""
import argparse
import glob
import hashlib
import json
import os

import torch


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def collect_tensors(obj, prefix="", depth=0, out=None):
    """递归收集嵌套 dict/list 中的全部张量（包装 checkpoint 兼容）。"""
    if out is None:
        out = {}
    if depth > 6:
        return out
    if torch.is_tensor(obj):
        out[prefix or "<root>"] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect_tensors(v, f"{prefix}.{k}" if prefix else str(k), depth + 1, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            collect_tensors(v, f"{prefix}[{i}]", depth + 1, out)
    return out


def describe(obj):
    info = {"top_type": type(obj).__name__}
    if isinstance(obj, dict):
        info["wrapper_keys"] = sorted(map(str, obj.keys()))[:20]
    tensors = collect_tensors(obj)
    info["num_tensors"] = len(tensors)
    info["num_params"] = int(sum(v.numel() for v in tensors.values()))
    bad = [k for k, v in tensors.items()
           if v.is_floating_point() and not torch.isfinite(v).all()]
    info["nonfinite_tensors"] = bad[:20]
    info["num_nonfinite"] = len(bad)
    info["shape_sample"] = {k: list(v.shape) for k, v in list(tensors.items())[:8]}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--pattern", default="*.pt")
    ap.add_argument("--out", default="weight_load_check.json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.weights_dir, "**", a.pattern), recursive=True))
    results, n_fail = [], 0
    for p in files:
        rec = {"path": p, "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
            rec.update(describe(obj))
            rec["load_ok"] = True
            rec["finite_ok"] = rec.get("num_nonfinite", 0) == 0
        except Exception as e:  # noqa: BLE001
            rec["load_ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            n_fail += 1
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False))
    summary = {"weights_dir": a.weights_dir, "pattern": a.pattern,
               "num_files": len(files), "load_failures": n_fail,
               "all_load_ok": n_fail == 0,
               "all_finite_ok": all(r.get("finite_ok", False) for r in results),
               "files_without_tensors": [r["path"] for r in results
                                         if r.get("load_ok") and r.get("num_tensors", 0) == 0],
               "torch_version": torch.__version__}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "files": results}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
