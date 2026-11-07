# -*- coding: utf-8 -*-
"""标签工程测试：t_s 提取（hs 1→0 翻转）、0/1-based 约定、t_s_row/eol/deg_cols、官方表核对逻辑。"""
import numpy as np
import pytest


def test_labels_synthetic(syn_h5, tmp_path):
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    from tsfm_acpe.data import labels as L

    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": syn_h5, "data.dataset": "SYN"})
    ad = get_adapter(cfg)
    df, chk = L.build_or_load(ad, str(tmp_path))

    by = {int(r.unit): r for r in df.itertuples()}
    assert set(by) == {101, 102, 111}
    for u in (101, 102, 111):
        assert by[u].t_s_cycle == 4          # 0-based
        assert by[u].t_s_official == 5       # 1-based = +1（pilot 约定）
        assert by[u].eol_cycle == 5
    assert by[101].t_s_row == 2000           # dev 首台 first_row=0，cycle4 首行
    assert by[102].t_s_row == 3000 + 2000    # dev 次台 first_row=3000
    assert by[111].split == "test"
    assert sorted(by[101].deg_cols if isinstance(by[101].deg_cols, list) else []) == [0]
    assert chk["applicable"] is False        # SYN 无官方表


def test_official_check_logic():
    import pandas as pd
    from tsfm_acpe.data import labels as L
    df = pd.DataFrame([dict(unit=11, t_s_official=19), dict(unit=14, t_s_official=36)])
    res = L.check_official(df, "DS02")
    assert res["applicable"] and res["all_match"] and res["n_checked"] == 2
    df2 = pd.DataFrame([dict(unit=11, t_s_official=18)])
    assert L.check_official(df2, "DS02")["all_match"] is False


def test_labels_csv_roundtrip(syn_h5, tmp_path):
    """labels.csv 单来源：二次加载与首次构建一致（含 deg_cols 反序列化）。"""
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    from tsfm_acpe.data import labels as L
    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": syn_h5, "data.dataset": "SYN"})
    ad = get_adapter(cfg)
    df1, _ = L.build_or_load(ad, str(tmp_path))
    df2, _ = L.build_or_load(ad, str(tmp_path))
    assert df1[["unit", "t_s_cycle", "t_s_row"]].equals(df2[["unit", "t_s_cycle", "t_s_row"]])
    r = L.label_row(df2, 111)
    assert list(r.deg_cols) == [0]
