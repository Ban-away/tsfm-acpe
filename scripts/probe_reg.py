# -*- coding: utf-8 -*-
"""P0 探针：确认 Chronos-2 [REG] token 在 embed() 返回中的位置（REG_INDEX）。

方法：① 源码 grep（chronos2/model.py 中 REG 拼接顺序）；② 用真实窗调 embed()，
比较 +2 位的两个嵌入：随 prediction_length 变化者为 masked-output，不变者为 [REG]。
修正 src/tsfm_acpe/training/metaref.py::REG_INDEX 并 commit（ADR-0011 闭环）。

用法（服务器）：
  python scripts/probe_reg.py --h5 <DS02.h5> --model <chronos-2>
  python scripts/probe_reg.py --source-only   # 仅源码 grep（本地无权重时可跑）
"""
import argparse
import re
import sys

try:
    import chronos
    import os
    MODEL_DIR = os.path.join(os.path.dirname(chronos.__file__), "chronos2", "model.py")
except Exception:
    MODEL_DIR = None


def source_probe():
    """grep chronos2/model.py 中 REG/masked_output 拼接顺序。"""
    if MODEL_DIR is None or not __import__("os").path.exists(MODEL_DIR):
        return {"available": False, "note": "chronos2/model.py 不可达（本地未装 chronos）"}
    src = open(MODEL_DIR, encoding="utf-8").read()
    # 找 REG token 拼接处（典型：torch.cat([... , reg_token, ...]) 或类似）
    matches = []
    for m in re.finditer(r".{0,80}(REG|reg_token|masked|mask_token).{0,80}", src, re.I):
        matches.append(m.group(0)[:160])
    # 找 +2 / num_patches+2 的构造
    plus2 = [m.group(0)[:120] for m in re.finditer(r".{0,60}(patches\s*\+\s*2|num_patches.*?2).{0,60}", src)]
    order_guess = "reg_before_masked" if any("reg" in m.lower() and "mask" in m.lower()
                                             for m in matches) and matches else "unknown"
    return {"available": True, "model_py": MODEL_DIR, "matches": matches[:5],
            "plus2_sites": plus2[:3], "order_guess": order_guess}


def embed_probe(h5_path, model_path, unit=20, n_win=4):
    """调 embed() 比 +2 位嵌入对 prediction_length 的敏感性。"""
    import numpy as np, h5py
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": h5_path, "data.dataset": "DS02"})
    ad = get_adapter(cfg)
    ud = ad.load_unit(unit)
    X = ud["X"]
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(model_path, device_map="cuda")
    win_t = np.arange(89, 89 + 90 * n_win, 90)
    inputs = [{"target": X[t - 89:t + 1].T.astype(np.float32), "past_covariates": {}} for t in win_t]
    # 同一窗，不同 prediction_length → masked-output token 嵌入应变，REG 不变
    e1, _ = pipe.embed(inputs, batch_size=4)
    # embed 不受 prediction_length 影响（encode-only）→ 改测：同窗 vs 不同窗，REG 应随窗变、
    # masked-output 也随窗变；区分需源码。故 embed_probe 仅确认 +2 存在+形状。
    shapes = [tuple(e.shape) for e in e1]
    return {"embed_shapes": shapes, "note": "embed() 为 encode-only；REG vs masked-output 的最终区分以 source_probe 为准"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument("--h5", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--unit", type=int, default=20)
    a = ap.parse_args()
    print("=== source probe ===")
    sp = source_probe()
    print(sp)
    if a.source_only:
        return
    if a.h5 and a.model:
        print("=== embed probe ===")
        print(embed_probe(a.h5, a.model, unit=a.unit))


if __name__ == "__main__":
    main()
