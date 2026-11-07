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
        """逐 unit 提取 t_s（hs 1→0 翻转周期）等 —— pilot p0_labels 的等价移植。

        列：unit, split, t_s_cycle(0-based), t_s_official(1-based), t_s_row(全局行), eol_cycle, eol_row,
            t_thr_cycle(T 严重度阈 -0.005), n_rows, deg_cols(T<-1e-6 的列)
        """
        import h5py
        rows = []
        with h5py.File(self.path, "r") as f:
            for sp in ("dev", "test"):
                A, T = f[f"A_{sp}"][:], f[f"T_{sp}"][:]
                first_global = 0
                for u in np.unique(A[:, 0]).astype(int):
                    m = A[:, 0] == u
                    Au, Tu = A[m], T[m]
                    first_row = int(np.argmax(m))
                    cyc, hs = Au[:, 1].astype(int), Au[:, 3]
                    hs_c = pd.Series(hs).groupby(cyc).mean()
                    t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else -1
                    tmin_c = pd.Series(Tu.min(axis=1)).groupby(cyc).mean()
                    t_thr = int(np.argmax(tmin_c.values < -0.005)) if (tmin_c.values < -0.005).any() else -1
                    t_s_row = first_row + int(np.argmax(cyc == t_s)) if t_s >= 0 else -1
                    rows.append(dict(unit=int(u), split=sp, t_s_cycle=t_s, t_s_official=t_s + 1,
                                     t_s_row=t_s_row, eol_cycle=int(cyc.max()),
                                     eol_row=first_row + len(cyc) - 1, t_thr_cycle=t_thr,
                                     n_rows=int(m.sum()),
                                     deg_cols=sorted(set(np.where(Tu < -1e-6)[1].tolist()))))
        return pd.DataFrame(rows)
