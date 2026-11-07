# -*- coding: utf-8 -*-
"""Petrobras 真实工业燃机数据适配器（单 CSV：role + offset_seconds + 79 测点）。

三段 role（normal / test-0 / test-1，实测列值以文件为准）时间不连续 → 三段独立口径、严禁跨段窗（手册 §1.3）。
无逐点异常标签：验证口径 = ①三段分数分布序关系（Mann-Whitney）；②normal 段合成注入轴（injection/faults.py）。
段被视为伪机组：unit 命名 "petro_<role>"。无工况向量 W（Q 支路退化为单箱，k_bins=1）。
"""
import numpy as np
import pandas as pd

META_COLS = ["role", "offset_seconds"]


class PetrobrasAdapter:
    kind = "petrobras"

    def __init__(self, cfg):
        self.path = cfg["data"]["path"]
        if not self.path:
            raise ValueError("data.path 必须指向 Petrobras_DataSet.csv")
        self._df = None
        self.roles = None

    def _load(self):
        if self._df is None:
            self._df = pd.read_csv(self.path)
            self.roles = list(dict.fromkeys(self._df["role"].tolist()))  # 保序去重
        return self._df

    def sensor_cols(self):
        df = self._load()
        return [c for c in df.columns if c not in META_COLS]

    def var_names(self):
        return self.sensor_cols(), []

    def units(self, which=("calib", "hold", "test")):
        self._load()
        return [f"petro_{r}" for r in self.roles]

    def load_unit(self, pseudo_unit):
        df = self._load()
        role = pseudo_unit.replace("petro_", "", 1)
        seg = df[df["role"] == role].reset_index(drop=True)
        X = seg[self.sensor_cols()].to_numpy(np.float32)
        offs = seg["offset_seconds"].to_numpy(np.float64)
        return dict(A=None, X=X, W=np.zeros((len(seg), 0), np.float32), T=None,
                    cyc=np.zeros(len(seg), int), hs=None, first_row=0, n_rows=len(seg),
                    offset_seconds=offs, role=role)

    def build_labels(self):
        """无 t_s：仅登记段边界（三段独立口径的事实记录）。"""
        self._load()
        rows = []
        for r in self.roles:
            seg = self._df[self._df["role"] == r]
            steps = sorted(set(np.diff(seg["offset_seconds"].to_numpy()).tolist()))
            rows.append(dict(unit=f"petro_{r}", split=r, t_s_cycle=-1, t_s_official=-1, t_s_row=-1,
                             eol_cycle=-1, eol_row=len(seg) - 1, t_thr_cycle=-1, n_rows=len(seg),
                             deg_cols=[], offset_steps=steps))
        return pd.DataFrame(rows)
