# -*- coding: utf-8 -*-
"""真实数据回归（mark: realdata——数据缺失自动 skip；服务器与本地各跑一次）。

DS02 标签 9/9 官方一致（G5 回归）、C-MAPSS FD001 解析、Petrobras 三段装载。
"""
import os

import numpy as np
import pytest

DS02 = os.environ.get("TSFM_DS02", r"D:\Development\paper\data\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5")
CMAPSS_DIR = os.environ.get("TSFM_CMAPSS", r"D:\Development\paper\data\C-MAPSS")
PETRO = os.environ.get("TSFM_PETRO", r"D:\Development\paper\data\Petrobras\Petrobras_DataSet.csv")


@pytest.mark.realdata
@pytest.mark.skipif(not os.path.exists(DS02), reason="DS02 h5 不存在")
def test_ds02_labels_official(tmp_path):
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    from tsfm_acpe.data import labels as L
    cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
    ad = get_adapter(cfg)
    df, chk = L.build_or_load(ad, str(tmp_path))
    assert chk["applicable"] and chk["all_match"], chk        # G5：9/9
    assert chk["n_checked"] == 9
    units = set(int(u) for u in df["unit"])
    assert {2, 5, 10, 16, 18, 20, 11, 14, 15} <= units


@pytest.mark.realdata
@pytest.mark.skipif(not os.path.isdir(CMAPSS_DIR), reason="C-MAPSS 目录不存在")
def test_cmapss_fd001():
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    cfg = load_config(None, {"data.kind": "cmapss", "data.path": CMAPSS_DIR, "data.dataset": "FD001",
                             "data.splits": {"train": [], "calib": [], "hold": [], "test": []}})
    ad = get_adapter(cfg)
    lab = ad.build_labels()
    assert len(lab) == 100                                     # FD001 共 100 台
    ud = ad.load_unit(1)
    assert ud["X"].shape[1] == 14 and ud["W"].shape[1] == 3
    r = lab[lab["unit"] == 1].iloc[0]
    assert 0 < r["t_s_cycle"] < r["n_rows"]                    # onset 代理（RUL<125）在轨迹内


@pytest.mark.realdata
@pytest.mark.skipif(not os.path.exists(PETRO), reason="Petrobras CSV 不存在")
def test_petrobras_segments():
    from tsfm_acpe.config import load_config
    from tsfm_acpe.data import get_adapter
    cfg = load_config(None, {"data.kind": "petrobras", "data.path": PETRO, "data.dataset": "PETRO"})
    ad = get_adapter(cfg)
    sensors = ad.sensor_cols()
    assert len(sensors) == 79
    units = ad.units()
    assert any("normal" in u for u in units)
    ud = ad.load_unit(units[0])
    assert ud["X"].shape[1] == 79 and ud["W"].shape[1] == 0    # 无工况向量 → Q 支路单箱
    lab = ad.build_labels()
    assert set(lab["t_s_cycle"]) == {-1}                       # 无逐点标签（三段独立口径）
