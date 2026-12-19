# -*- coding: utf-8 -*-
"""标签单来源（手册 §2.4）：labels.csv 构建/加载 + 官方表核对。

v2 约定（P0-A 修复，2026-12-18）：循环号一律取**文件内真实值**（DS02 为 1-based，合成数据可为
0-based 或非连续）；t_s_cycle = t_s_official = t_s_cycle_true = 首个 hs==0 行的真实循环号，
不再做 +1 换算。旧约定"数据 cycle 0-based、t_s_official=t_s_cycle+1"仅在循环从 1 开始且连续时
碰巧成立，是 DS02 444 窗误标的根源，已废止。

缓存（v2）：键 = sha256(原文件哈希 + 机组拆分 + 窗长 + 步长 + 标签版本 + 代码版本)，
文件名 labels_{ds}_v2_{key16}.csv + 同名 .meta.json（键成分快照）。
**绝不读写旧版 labels_{ds}.csv**；旧缓存目录只读保留（legacy=True 仅用于复现修复前运行，
新实验一律 v2）。禁止覆盖运行中任务的输入。

OFFICIAL_TS 目前仅 DS02 经 pilot 逐台核实（9/9）；其余 DS 的官方表值在阶段 0 从数据集论文抄录补全（TODO 标注）。
"""
import hashlib
import json
import os
import subprocess
import time
import numpy as np
import pandas as pd

# 标签算法版本（build_labels v2：首个 hs==0 原始行号定位，真实循环号另存）
LABEL_VERSION = "v2_hsrow_20261218"

# DS02（pilot G5 已验证 9/9 一致；1-based 官方 t_s）
OFFICIAL_TS = {
    "DS02": {2: 17, 5: 17, 10: 17, 16: 16, 18: 17, 20: 17, 11: 19, 14: 36, 15: 24},
    # TODO(阶段0/E01): DS01/DS03/DS04/DS05/DS06/DS07/DS08a/DS08c 从官方论文表抄录
}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _code_version():
    """代码版本：git HEAD + 标签模块源码哈希（未提交改动也能区分）；无git时仅源码哈希。"""
    h = hashlib.md5()
    for fn in ("ncmapss.py", "labels.py"):
        with open(os.path.join(os.path.dirname(__file__), fn), "rb") as f:
            h.update(f.read())
    src = h.hexdigest()[:8]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    try:
        out = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()[:12] + "+src" + src
    except Exception:
        pass
    return "src-" + src


def cache_key_components(adapter, ds, window_len=None, stride=None, code_version=None):
    """v2 缓存键成分：原文件哈希+机组拆分+窗长+步长+标签版本+代码版本。"""
    splits = getattr(adapter, "splits", {}) or {}
    return {
        "file_sha256": _sha256_file(adapter.path),
        "dataset": ds,
        "splits": {k: sorted(int(x) for x in v) for k, v in splits.items()},
        "window_len": window_len,
        "stride": stride,
        "label_version": LABEL_VERSION,
        "code_version": code_version or _code_version(),
    }


def build_or_load(adapter, cache_dir, dataset=None, official_check=True, *,
                  window_len=None, stride=None, code_version=None, legacy=False):
    """构建 labels 并缓存 csv；返回 (labels_df, check_result dict)。

    v2（默认）：缓存文件 labels_{ds}_v2_{key16}.csv，键成分见 cache_key_components；
    不触碰旧版 labels_{ds}.csv。window_len/stride 进入键（标签本身与窗无关，但协议
    追溯要求记录）；调用方应显式传入（如 W=60, stride=60）。
    legacy=True：沿用旧版 labels_{ds}.csv 路径（只读复现修复前运行用；缺失时仍会
    构建并写入旧文件名——仅限明确复现旧协议时使用，新实验禁用）。
    """
    os.makedirs(cache_dir, exist_ok=True)
    ds = (dataset or getattr(adapter, "dataset", None) or getattr(adapter, "fd", None)
          or adapter.kind)
    comp = None
    meta_path = None
    if legacy:
        path = os.path.join(cache_dir, f"labels_{ds}.csv")
    else:
        comp = cache_key_components(adapter, ds, window_len, stride, code_version)
        key = hashlib.sha256(json.dumps(comp, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        path = os.path.join(cache_dir, f"labels_{ds}_v2_{key}.csv")
        meta_path = os.path.join(cache_dir, f"labels_{ds}_v2_{key}.meta.json")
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
        if meta_path is not None:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"key_components": comp, "cache_file": os.path.basename(path),
                           "source_path": str(adapter.path), "n_units": int(len(df)),
                           "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, f,
                          ensure_ascii=False, indent=1)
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
