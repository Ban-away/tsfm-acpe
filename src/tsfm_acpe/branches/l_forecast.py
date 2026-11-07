# -*- coding: utf-8 -*-
"""支路L：冻结 Chronos-2 一步分位数预测偏离分 z（docx §三(二)；pilot batch_predict/score_rows/window_agg 移植）。

Chronos-2 list-of-dicts 契约（pilot 实测）：
  输入  {"target": (C,T) float 数组, "past_covariates": {name: (T,)}}
  输出  predict_quantiles(inputs, prediction_length=H, quantile_levels, batch_size) → (quantiles, mean)
        quantiles[i] = (C, H, n_q)
惊讶分（z_norm，主分数）：s = max(max(qlo−x_next,0), x_next−qhi) / (qhi−qlo+1e-8)，通道 top-k 均值。
残差分（z_res，对照）：|x_next − q50| / 通道std，通道 top-k 均值。

依赖 chronos-forecasting + torch（可选安装 extra 'l'）；不可用时 score_unit 抛出带指引的异常，
run.py 会自动降级为"仅 Q 支路"（E00b/阶段3 调参在缓存分数上跑，无需 GPU）。
"""
import time
import numpy as np


def chronos_available():
    try:
        import chronos  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


class LForecast:
    def __init__(self, model="amazon/chronos-2", device_map="cuda", quantiles=(0.05, 0.5, 0.95),
                 W=90, H=1, topk=3, batch=32):
        self.model_name, self.device_map = model, device_map
        self.quantiles = list(quantiles)
        self.W, self.H, self.topk, self.batch = W, H, topk, batch
        self.pipe = None

    @classmethod
    def from_cfg(cls, cfg):
        l = cfg["l"]
        w = cfg["window"]
        return cls(l["model"], l["device_map"], l["quantiles"], w["W"], w["H"], l["topk"], w["batch"])

    def load(self):
        if self.pipe is None:
            if not chronos_available():
                raise RuntimeError("chronos-forecasting/torch 不可用：pip install 'tsfm-acpe[l]'（或降级 --skip-l）")
            from chronos import Chronos2Pipeline
            self.pipe = Chronos2Pipeline.from_pretrained(self.model_name, device_map=self.device_map)
        return self.pipe

    # ---------- 单批预测（pilot batch_predict 等价） ----------
    def batch_predict(self, X, Wm, win_t, cov_names):
        import torch as _torch
        W, H = self.W, self.H
        inputs = []
        for t in win_t:
            sl = slice(t - W + 1, t + 1)
            inputs.append({
                "target": X[sl].T.astype(np.float32),
                "past_covariates": {c: Wm[sl, j].astype(np.float32) for j, c in enumerate(cov_names)},
            })
        quantiles, mean = self.pipe.predict_quantiles(
            inputs, prediction_length=H, quantile_levels=self.quantiles, batch_size=64)
        q = np.stack([x.detach().cpu().numpy() if isinstance(x, _torch.Tensor) else np.asarray(x)
                      for x in quantiles])
        return q  # (B, C, H, n_q)

    # ---------- 评分（pilot score_rows + window_agg 等价） ----------
    def score_rows(self, q, x_next, ch_std=None):
        qlo, q50, qhi = q[:, :, 0, 0], q[:, :, 0, 1], q[:, :, 0, 2]
        s_norm = np.maximum(np.maximum(qlo - x_next, 0.0), x_next - qhi) / (qhi - qlo + 1e-8)
        if ch_std is None:
            ch_std = np.ones(x_next.shape[1], dtype=np.float32)
        s_res = np.abs(x_next - q50) / (ch_std[None, :] + 1e-8)
        return s_norm, s_res

    def window_agg(self, s):
        idx = np.argsort(s, axis=1)[:, -self.topk:]
        return np.take_along_axis(s, idx, axis=1).mean(axis=1)

    # ---------- 整台评分 ----------
    def score_unit(self, X, Wm, win_t, cov_names, log=print):
        """→ dict(rows, z_norm, z_res, ms_per_window)；rows = win_t + 1（预测目标行，unit 内局部行号）"""
        self.load()
        zn, zr, rows_pred = [], [], []
        t0 = time.time()
        first_ms = None
        for i in range(0, len(win_t), self.batch):
            wb = win_t[i:i + self.batch]
            q = self.batch_predict(X, Wm, wb, cov_names)
            if first_ms is None:
                first_ms = (time.time() - t0) / len(wb) * 1000  # 首批含预热，另计稳态
            x_next = X[wb + self.H]
            sn, sr = self.score_rows(q, x_next)
            zn.append(self.window_agg(sn))
            zr.append(self.window_agg(sr))
            rows_pred.append(wb + self.H)
        t1 = time.time()
        n = len(win_t)
        return dict(rows=np.concatenate(rows_pred), z_norm=np.concatenate(zn), z_res=np.concatenate(zr),
                    ms_per_window=(t1 - t0) / max(n, 1) * 1000, total_s=t1 - t0)
