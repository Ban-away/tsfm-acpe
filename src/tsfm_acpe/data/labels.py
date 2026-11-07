# -*- coding: utf-8 -*-
"""标签单来源（手册 §2.4）：labels.csv 构建/加载 + 官方表核对。

约定（pilot 教训，全仓库统一）：数据 cycle 列 0-based；官方表 t_s 1-based；核对用 t_s_official = t_s_cycle + 1。
OFFICIAL_TS 目前仅 DS02 经 pilot 逐台核实（9/9）；其余 DS 的官方表值在阶段 0 从数据集论文抄录补全（TODO 标注）。
"""
import json
import os
import numpy as np
import pandas as pd

# DS02（pilot G5 已验证 9/9 一致；1-based 官方 t_s）
OFFICIAL_TS = {
    "DS02": {2: 17, 5: 17, 10: 17, 16: 16, 18: 17, 20: 17, 11: 19, 14: 36, 15: 24},
    # TODO(阶段0/E01): DS01/DS03/DS04/DS05/DS06/DS07/DS08a/DS08c 从官方论文表抄录
}


def build_or_load(adapter, cache_dir, dataset=None, official_check=True):
    """构建 labels 并缓存 csv；返回 (labels_df, check_result dict)。"""
    os.makedirs(cache_dir, exist_ok=True)
    ds = (dataset or getattr(adapter, "dataset", None) or getattr(adapter, "fd", None)
          or adapter.kind)
    path = os.path.join(cache_dir, f"labels_{ds}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "deg_cols" in df.columns:
            df["deg_cols"] = df["deg_cols"].apply(_parse_list)
    else:
        df = adapter.build_labels()
        out = df.copy()
        if "deg_cols" in out.columns:
            out["deg_cols"] = out["deg_cols"].apply(json.dumps)
        out.to_csv(path, index=False)
    chk = check_official(df, ds) if official_check and adapter.kind == "ncmapss" else {"applicable": False}
    return df, chk


def _parse_list(x):
    if isinstance(x, list):
        return x
    try:
        return json.loads(x)
    except Exception:
        return []


def check_official(labels_df, dataset):
    """G5 门：hs 翻转周期(1-based) 与官方表逐台一致。"""
    off = OFFICIAL_TS.get(dataset)
    if not off:
        return {"applicable": False, "reason": f"无 {dataset} 官方表记录（阶段0补录后启用）"}
    bad = []
    n = 0
    for r in labels_df.itertuples():
        if r.unit in off:
            n += 1
            if int(r.t_s_official) != off[r.unit]:
                bad.append((int(r.unit), int(r.t_s_official), off[r.unit]))
    return {"applicable": True, "n_checked": n, "all_match": not bad, "mismatch": bad}


def label_row(labels_df, unit):
    r = labels_df[labels_df["unit"] == unit]
    if len(r) != 1:
        raise KeyError(f"labels 中 unit {unit} 出现 {len(r)} 次")
    return next(r.itertuples())
