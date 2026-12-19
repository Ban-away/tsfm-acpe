# -*- coding: utf-8 -*-
"""N-CMAPSS h5 适配器。

h5 结构（官方发布，DS02-006 实测）：
  A_{dev,test}   (n,4)：unit, cycle, idx, hs（hs 健康位 1→0 翻转 = 官方 t_s）
  X_s_{dev,test} (n,14) 传感器；X_v 虚拟通道；W_{dev,test} (n,d) 飞行条件；T_{dev,test} 健康调制参数
  X_s_var / W_var：通道名（bytes）

移植自 legacy/pilot/pilot_run.py 的 load_unit / unit_split_of / p0_labels（v4c 验证，G5 9/9 一致）。
"""
import numpy as np
import pandas as pd


class NCMAPSSAdapter:
    kind = "ncmapss"

    def __init__(self, cfg):
        self.path = cfg["data"]["path"]
        if not self.path:
            raise ValueError("data.path 必须指向 N-CMAPSS h5 文件")
        self.dataset = cfg["data"].get("dataset")
        self.splits = cfg["data"]["splits"]
        self._unit_split = {}
        self._names = None

    # ---------- 基础 ----------
    def var_names(self):
        if self._names is None:
            import h5py
            with h5py.File(self.path, "r") as f:
                tgt = [x.decode() for x in f["X_s_var"][:]]
                cov = [x.decode() for x in f["W_var"][:]]
            self._names = (tgt, cov)
        return self._names

    def split_of(self, u):
        """h5 内部 dev/test 划分：按 A 矩阵成员判定（pilot unit_split_of 的数据驱动版）"""
        if u not in self._unit_split:
            import h5py
            with h5py.File(self.path, "r") as f:
                for sp in ("dev", "test"):
                    if u in set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()):
                        self._unit_split[u] = sp
                        break
                else:
                    raise KeyError(f"unit {u} 不在 {self.path}")
        return self._unit_split[u]

    def units(self, which=("calib", "hold", "test")):
        out = []
        for w in which:
            out.extend(self.splits.get(w, []))
        return out

    # ---------- 装载 ----------
    def load_unit(self, u):
        """→ dict(A, X, W, T, cyc, hs, first_row, n_rows)（pilot load_unit + T/cyc/hs 直读）"""
        import h5py
        sp = self.split_of(u)
        with h5py.File(self.path, "r") as f:
            A = f[f"A_{sp}"][:]
            X = f[f"X_s_{sp}"][:]
            Wm = f[f"W_{sp}"][:]
            T = f[f"T_{sp}"][:]
        m = A[:, 0] == u
        idx = np.where(m)[0]
        return dict(A=A[m].astype(np.float64), X=X[m].astype(np.float32), W=Wm[m].astype(np.float32),
                    T=T[m].astype(np.float32), cyc=A[m, 1].astype(int), hs=A[m, 3].astype(np.float64),
                    first_row=int(idx[0]), n_rows=int(m.sum()))

    def all_units_in_file(self):
        import h5py
        out = []
        with h5py.File(self.path, "r") as f:
            for sp in ("dev", "test"):
                out += [(u, sp) for u in np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()]
        return out

    # ---------- 标签 ----------
    def build_labels(self):
        """逐 unit 提取退化起点 —— v2_hsrow（P0-A 修复，2026-12-18）。

        修复内容（总方案§3.1）：
        - 旧实现把 argmax(hs_c.values<0.999) 返回的**位置**（排序后循环数组的 0 基下标）
          当作循环号与 cyc 比较（cyc==t_s）。DS02 循环从 1 开始且连续时，位置=循环号-1，
          导致 t_s_row 落在退化起点**前一个循环**的首行，4 台测试机组共 444 个健康窗被误标。
        - v2 按原文件机组分组（首次出现顺序，行序保持原文件），用**首个 hs==0 的原始行号 r**
          定位退化：t_s_row=全局原始行号，t_s_row_local=机组内行号，另存真实循环号
          t_s_cycle_true=cyc[r]。t_s_cycle/t_s_official 一律等于真实循环号（DS02 文件内
          循环即 1-based，与官方表一致；不再做 +1 换算）。
        - 特殊情况单列布尔标志：all_healthy（无 hs==0，t_s_row=-1，**禁止当作第 0 行**）、
          degraded_at_start（首行即 hs==0）、state_rollback（hs 出现 0→1 回跳）、
          within_cycle_flip（同一循环内 hs 不一致）、onset_at_cycle_boundary（起点在循环边界）、
          hs_nonbinary（hs 取值超出 {0,1}）。
        - t_thr_cycle 同样改为真实循环号（按 groupby 索引取值，不再用位置）。
        - 机组行不连续时抛错，拒绝在乱序数据上打标签。

        列：unit, split, t_s_cycle(=真实循环号), t_s_official(=真实循环号), t_s_row(全局原始行),
            t_s_row_local, t_s_cycle_true, eol_cycle, eol_row, t_thr_cycle(真实循环号), n_rows,
            all_healthy, degraded_at_start, state_rollback, within_cycle_flip,
            onset_at_cycle_boundary, hs_nonbinary, label_version, deg_cols(T<-1e-6 的列)
        """
        import h5py
        from .labels import LABEL_VERSION
        rows = []
        with h5py.File(self.path, "r") as f:
            for sp in ("dev", "test"):
                A, T = f[f"A_{sp}"][:], f[f"T_{sp}"][:]
                for u in pd.unique(A[:, 0]).astype(int):  # 原文件首次出现顺序
                    m = A[:, 0] == u
                    idx = np.flatnonzero(m)
                    if idx[-1] - idx[0] + 1 != len(idx):
                        raise ValueError(f"unit {u} 在 {sp} 分区行不连续，拒绝打标签")
                    Au, Tu = A[m], T[m]  # 保持原文件行序
                    first_row = int(idx[0])
                    cyc, hs = Au[:, 1].astype(int), Au[:, 3]
                    n = len(cyc)
                    zero_idx = np.flatnonzero(hs == 0)
                    all_healthy = len(zero_idx) == 0
                    start = int(zero_idx[0]) if not all_healthy else -1
                    t_s_row = first_row + start if start >= 0 else -1
                    t_s_cycle_true = int(cyc[start]) if start >= 0 else -1
                    state_rollback = bool(np.any(np.diff(hs) > 0))
                    within_cycle_flip = bool((pd.Series(hs).groupby(cyc).nunique() > 1).any())
                    onset_at_cycle_boundary = bool(start > 0 and cyc[start] != cyc[start - 1])
                    hs_nonbinary = bool(not set(np.unique(hs).tolist()) <= {0.0, 1.0})
                    tmin_c = pd.Series(Tu.min(axis=1)).groupby(cyc).mean()
                    below = tmin_c.index[tmin_c.values < -0.005]
                    t_thr = int(below[0]) if len(below) else -1
                    rows.append(dict(unit=int(u), split=sp,
                                     t_s_cycle=t_s_cycle_true, t_s_official=t_s_cycle_true,
                                     t_s_row=t_s_row, t_s_row_local=start,
                                     t_s_cycle_true=t_s_cycle_true,
                                     eol_cycle=int(cyc.max()), eol_row=first_row + n - 1,
                                     t_thr_cycle=t_thr, n_rows=n,
                                     all_healthy=all_healthy, degraded_at_start=bool(start == 0),
                                     state_rollback=state_rollback, within_cycle_flip=within_cycle_flip,
                                     onset_at_cycle_boundary=onset_at_cycle_boundary,
                                     hs_nonbinary=hs_nonbinary, label_version=LABEL_VERSION,
                                     deg_cols=sorted(set(np.where(Tu < -1e-6)[1].tolist()))))
        return pd.DataFrame(rows)
