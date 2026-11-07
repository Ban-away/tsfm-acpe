# -*- coding: utf-8 -*-
"""支路Q：同机纵向基线评分（docx §三(一)；pilot v4c 已验证实现的忠实移植 + 可配置扩展）。

流程（docx 五步）：
  ① 参考段 = 前 early_w 窗（准健康段内）；② 工况分箱 = 对窗末行飞行条件 W 做 KMeans(k_bins)；
  ③ 冻结包络 = 每箱每通道早期 lo/hi 分位（默认 5/95），建后不更新；
  ④ 当前窗打分 = 窗末行实测值超包络程度按带宽归一，通道 top-k 均值；
     detrend ∈ {none, bin_mean, linear}：
       bin_mean —— 按箱减去该箱早期均值（pilot v4c 实际实现，已验证）；
       linear  —— 对早期窗序做一元线性拟合并全程扣除（docx §三(一)④ 文字表述；E03 网格对比）→ ADR-0005；
  ⑤ 分数语义：健康窗 s≈0，退化后期为正（Pilot：0.0066–0.0668，5/6 台）。

与 pilot score_q 的逐行等价性由 tests/test_qbaseline.py::test_pilot_equivalence 锁定。
"""
import numpy as np


class QBaseline:
    def __init__(self, early_w=2000, k_bins=6, min_per_bin=10, lo=5.0, hi=95.0,
                 topk=3, detrend="bin_mean", seed=0):
        self.early_w = early_w
        self.k_bins = k_bins
        self.min_per_bin = min_per_bin
        self.lo, self.hi = lo, hi
        self.topk = topk
        self.detrend = detrend
        self.seed = seed

    @classmethod
    def from_cfg(cls, cfg):
        q = cfg["q"]
        return cls(q["early_w"], q["k_bins"], q["min_per_bin"], q["lo"], q["hi"],
                   q["topk"], q["detrend"], q["seed"])

    # ---------- 主入口 ----------
    def fit_score(self, X_end, W_end):
        """X_end (n_win, C) 窗末行传感器；W_end (n_win, d) 窗末行工况（d=0 → 单箱）。

        返回 dict：scores（聚合分）, scores_det（detrend 后 = Q_det）, bins, per_ch（n,C 逐通道归一超出，供归因）
        """
        n, C = X_end.shape
        early_mask = np.zeros(n, bool)
        early_mask[:min(self.early_w, n)] = True
        early_idx = np.where(early_mask)[0]
        if len(early_idx) < 50:
            z = np.zeros(n)
            return dict(scores=z, scores_det=z.copy(), bins=np.zeros(n, int), per_ch=np.zeros((n, C)))

        # ② 工况分箱（早期窗工况中心）
        if W_end.shape[1] > 0 and self.k_bins > 1:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=min(self.k_bins, len(early_idx)), n_init=3,
                        random_state=self.seed).fit(W_end[early_idx])
            bins_early = km.labels_
            bins_all = km.predict(W_end)
        else:
            bins_early = np.zeros(len(early_idx), int)
            bins_all = np.zeros(n, int)

        # ③ 冻结包络（每箱早期 lo/hi 分位）
        env = {}
        for b in np.unique(bins_early):
            m = bins_early == b
            if m.sum() < self.min_per_bin:
                continue
            Xb = X_end[early_idx[m]]
            env[int(b)] = (np.percentile(Xb, self.lo, axis=0), np.percentile(Xb, self.hi, axis=0))

        # ④ 打分：s_ch = max(max(lo-x,0), x-hi)/(hi-lo+eps)；聚合 = top-k 均值（pilot 公式）
        scores = np.zeros(n)
        per_ch = np.zeros((n, C))
        for b, (lo_b, hi_b) in env.items():
            m = bins_all == b
            if not m.any():
                continue
            x = X_end[m].astype(np.float64)
            s_ch = np.maximum(np.maximum(lo_b - x, 0.0), x - hi_b) / (hi_b - lo_b + 1e-8)
            per_ch[m] = s_ch
            k = min(self.topk, C)
            scores[m] = np.sort(s_ch, axis=1)[:, -k:].mean(axis=1)

        # ④' detrend
        scores_det = self._detrend(scores, bins_all, bins_early, early_idx)
        return dict(scores=scores, scores_det=scores_det, bins=bins_all, per_ch=per_ch)

    def _detrend(self, s, bins_all, bins_early, early_idx):
        sd = s.copy()
        if self.detrend == "none":
            return sd
        if self.detrend == "bin_mean":
            # pilot v4c 实现：按箱减早期均值（每箱早期样本 >= min_per_bin 才扣）
            for b in np.unique(bins_early):
                m_e = bins_early == b
                if m_e.sum() >= self.min_per_bin:
                    sd[bins_all == b] -= s[early_idx][m_e].mean()
            return sd
        if self.detrend == "linear":
            # docx 表述：早期窗序线性拟合，全程扣除
            t_e = early_idx.astype(np.float64)
            coef = np.polyfit(t_e, s[early_idx], 1)
            t_all = np.arange(len(s), dtype=np.float64)
            sd -= np.polyval(coef, t_all)
            return sd
        raise ValueError(f"未知 detrend 模式: {self.detrend}")
