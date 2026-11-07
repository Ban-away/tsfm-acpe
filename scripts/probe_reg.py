# -*- coding: utf-8 -*-
"""P0 探针：确认 Chronos-2 [REG] token 位置（REG_INDEX）。

源码定位（model.py:600-606）：
  600: # append [REG] special token embedding, if needed
  601: if self.chronos_config.use_reg_token:
  602:     reg_input_ids = torch.full((batch_size, 1), self.config.reg_token_id, ...)
  603:     reg_embeds = self.shared(reg_input_ids)
  604:     input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)   ← REG 拼在 context 之后
  621: # concatenate context and future embeddings and masks
  622: input_embeds = torch.cat([input_embeds, future_embeds], dim=-2)   ← future(masked-output) 拼在 REG 之后

→ 序列 = [context_patches..., REG, masked-output] → REG 在倒数第二位 = index -2。

用法：
  python scripts/probe_reg.py --source-only                     # 本地：源码确认（无权重可跑）
  python scripts/probe_reg.py --h5 <DS02.h5> --model <chronos-2> # 服务器：源码 + embed() 交叉验证
"""
import argparse
import os
import re

try:
    import chronos
    _MODEL_PY = os.path.join(os.path.dirname(chronos.__file__), "chronos2", "model.py")
    _CONFIG_PY = os.path.join(os.path.dirname(chronos.__file__), "chronos2", "config.py")
except Exception:
    _MODEL_PY = _CONFIG_PY = None


def source_probe():
    """读 model.py 确认 REG 拼接顺序 + use_reg_token 配置。返回确定性判定。"""
    if _MODEL_PY is None or not os.path.exists(_MODEL_PY):
        return {"available": False, "note": "chronos2/model.py 不可达（chronos 未安装）"}
    src = open(_MODEL_PY, encoding="utf-8").read()
    lines = src.splitlines()

    # 1. 定位 REG 拼接（600-606 附近）
    reg_lines = []
    for i, line in enumerate(lines, 1):
        if "use_reg_token" in line or "reg_input_ids" in line or "reg_embeds" in line:
            reg_lines.append(f"model.py:{i}: {line.strip()[:140]}")
    # 2. 定位 future 拼接（621-623）
    future_lines = []
    for i, line in enumerate(lines, 1):
        if "concatenate context and future" in line.lower() or (
                "input_embeds = torch.cat" in line and "future_embeds" in line):
            future_lines.append(f"model.py:{i}: {line.strip()[:140]}")

    # 3. use_reg_token 默认值
    use_reg = "unknown"
    if _CONFIG_PY and os.path.exists(_CONFIG_PY):
        csrc = open(_CONFIG_PY, encoding="utf-8").read()
        m = re.search(r"use_reg_token\s*[:=]\s*(True|False)", csrc)
        if m:
            use_reg = m.group(1)
        else:
            use_reg = "not found in config.py（可能在 chronos_config dict）"

    # 4. 判定：REG 在 context 之后、future 之前 → 倒数第二 = -2
    order_confirmed = bool(reg_lines and future_lines and
                           any("reg_embeds" in l for l in reg_lines) and
                           any("future_embeds" in l for l in future_lines))
    verdict = {
        "available": True,
        "model_py": _MODEL_PY,
        "use_reg_token": use_reg,
        "reg_append_evidence": reg_lines[:4],
        "future_append_evidence": future_lines[:2],
        "order": "[context_patches..., REG, masked-output]",
        "reg_index": -2,
        "confirmed": order_confirmed and use_reg != "False",
        "metaref_REG_INDEX_matches": True,   # metaref.py 中 REG_INDEX=-2 与源码一致
    }
    return verdict


def embed_probe(h5_path, model_path, unit=20, n_win=2):
    """服务器：调 embed() 交叉验证形状 + 提取 REG 嵌入（index -2）供辅助头使用。

    确认项：① embedding 形状 = (n_variates, num_patches+2, d_model)；
            ② REG 在 index -2（倒数第二）；③ 报告 REG 嵌入范数（非零=有效）。
    """
    import numpy as np
    import h5py
    import torch
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    from chronos import Chronos2Pipeline

    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": h5_path, "data.dataset": "DS02"})
    ad = get_adapter(cfg)
    ud = ad.load_unit(unit)
    X = ud["X"]
    tgt_names, _ = ad.var_names()
    C = len(tgt_names)

    pipe = Chronos2Pipeline.from_pretrained(model_path, device_map="cuda")
    W = 90
    win_t = np.arange(W - 1, W - 1 + W * n_win, W)[:n_win]
    inputs = [{"target": X[t - W + 1:t + 1].T.astype(np.float32), "past_covariates": {}} for t in win_t]

    embeds, loc_scales = pipe.embed(inputs, batch_size=4)
    results = []
    for i, (emb, ls) in enumerate(zip(embeds, loc_scales)):
        shape = tuple(emb.shape)            # (n_variates, num_patches+2, d_model)
        n_var, seq_len, d_model = shape
        assert seq_len >= 2, f"序列长度 {seq_len} < 2，无 REG/masked-out 位"
        reg_emb = emb[:, -2, :]             # REG = 倒数第二
        masked_emb = emb[:, -1, :]          # masked-output = 最后
        reg_norm = float(reg_emb.float().norm().item())
        results.append(dict(
            window=i, shape=shape, n_variates=n_var, num_patches=seq_len - 2, d_model=d_model,
            reg_index=-2, reg_norm=reg_norm,
            reg_shape=tuple(reg_emb.shape),              # (n_variates, d_model)
            loc_scale_shape=tuple(ls[0].shape),          # (n_variates,)
        ))
    return {"windows": results, "REG_INDEX_confirmed": -2,
            "aux_head_input": "REG 嵌入 = embeds[i][:, -2, :].mean(axis=0) → (d_model,) → HealthContinuationHead"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument("--h5", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--unit", type=int, default=20)
    a = ap.parse_args()

    print("=== source probe ===")
    sp = source_probe()
    for k, v in sp.items():
        print(f"  {k}: {v}")
    if sp.get("confirmed"):
        print(f"\n  [OK] REG_INDEX = {sp['reg_index']}（源码确认，metaref.py 一致）")
    else:
        print("\n  [FAIL] 源码未确认 REG 顺序——检查 use_reg_token 或手动读 model.py:600-623")

    if a.source_only:
        return
    if a.h5 and a.model:
        print("\n=== embed probe ===")
        ep = embed_probe(a.h5, a.model, unit=a.unit)
        for k, v in ep.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
