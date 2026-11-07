# -*- coding: utf-8 -*-
"""C-MAPSS FD001–004 适配器（标准 txt 格式）。

文件：train_FD00X.txt / test_FD00X.txt（unit cycle op1 op2 op3 s1..s21）、RUL_FD00X.txt（test 各机末尾 RUL）。
onset 代理：RUL < 125 的首个周期（手册 §7.3 约定，报告中须注明为代理口径）。
通道：剔除 7 个近零方差通道（s1,s5,s6,s10,s16,s18,s19，手册 §2.3）→ 14 通道与 N-CMAPSS 对齐。
"""
import os
import numpy as np
import pandas as pd

SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
EXCLUDE_SENSORS = {"s1", "s5", "s6", "s10", "s16", "s18", "s19"}
KEEP_SENSORS = [c for c in SENSOR_COLS if c not in EXCLUDE_SENSORS]
OP_COLS = ["op1", "op2", "op3"]
ONSET_RUL = 125


def _read_fd(path):
    names = ["unit", "cycle"] + OP_COLS + SENSOR_COLS
    df = pd.read_csv(path, sep=r"\s+", header=None, names=names)
    return df


class CMAPSSAdapter:
    kind = "cmapss"

    def __init__(self, cfg):
        self.dir = cfg["data"]["path"]
        self.fd = cfg["data"]["dataset"]  # 如 "FD001"
        if not self.dir:
            raise ValueError("data.path 必须指向 C-MAPSS 目录（含 train_FD00X.txt 等）")
        self.splits = cfg["data"]["splits"]
        self._train, self._test, self._rul = None, None, None

    def _load(self):
        if self._train is None:
            fd = self.fd
            self._train = _read_fd(os.path.join(self.dir, f"train_{fd}.txt"))
            self._test = _read_fd(os.path.join(self.dir, f"test_{fd}.txt"))
            with open(os.path.join(self.dir, f"RUL_{fd}.txt"), encoding="utf-8") as f:
                self._rul = [int(x) for x in f.read().split()]

    def units(self, which=("calib", "hold", "test")):
        self._load()
        want = set()
        for w in which:
            want |= set(self.splits.get(w, []))
        if want:
            return sorted(want)
        # 未显式给 splits：test 全集
        return sorted(self._test["unit"].unique().tolist())

    def var_names(self):
        return KEEP_SENSORS, OP_COLS

    def load_unit(self, u):
        """train 与 test 轨迹拼接（train 在前）；X=14 保持通道，W=3 工况列。"""
        self._load()
        tr = self._train[self._train["unit"] == u].sort_values("cycle")
        te = self._test[self._test["unit"] == u].sort_values("cycle")
        parts = [p for p in (tr, te) if len(p)]
        df = pd.concat(parts, ignore_index=True)
        X = df[KEEP_SENSORS].to_numpy(np.float32)
        W = df[OP_COLS].to_numpy(np.float32)
        cyc = df["cycle"].to_numpy(int)
        return dict(A=None, X=X, W=W, T=None, cyc=cyc, hs=None, first_row=0, n_rows=len(df), df=df)

    def build_labels(self):
        """onset 代理 = RUL<125 首周期。RUL(c)：train 段 = 全寿命−c；test 段 = rul_end + (n_test − c)。"""
        self._load()
        rows = []
        for u in sorted(set(self._train["unit"]) | set(self._test["unit"])):
            tr = self._train[self._train["unit"] == u].sort_values("cycle")
            te = self._test[self._test["unit"] == u].sort_values("cycle")
            n_tr, n_te = len(tr), len(te)
            rul_end = self._rul[u - 1] if u - 1 < len(self._rul) else None
            n_tot = n_tr + n_te
            # 逐行 RUL（0-based 行号 i）：train 行 RUL = n_tot - i；test 行同式（拼接后连续）
            rul = n_tot - np.arange(n_tot)
            # 校准：test 末行 RUL 应等于 rul_end
            if rul_end is not None and n_te > 0:
                rul = rul - (rul[-1] - rul_end)
            onset = int(np.argmax(rul < ONSET_RUL)) if (rul < ONSET_RUL).any() else -1
            rows.append(dict(unit=int(u), split="trainte", t_s_cycle=onset, t_s_official=onset + 1,
                             t_s_row=onset, eol_cycle=int(n_tot), eol_row=n_tot - 1,
                             t_thr_cycle=-1, n_rows=n_tot, deg_cols=[],
                             onset_proxy=f"RUL<{ONSET_RUL}", rul_end=rul_end))
        return pd.DataFrame(rows)
