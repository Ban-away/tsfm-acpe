# -*- coding: utf-8 -*-
"""M1 模型封装：Chronos-2 +（协变量模式 MetaRef）+ LoRA + 类型协变量 +（条件辅助头）。

实现路径决策（ADR-0012）：
- 默认"协变量模式"（非侵入、立即可跑）：参考条件化信息（ν 系列）作为 past-only 协变量经 Chronos-2
  原生协变量接口注入（零输入手术）；与 §2 表述的"3P→4P 结构手术"等价信息位、不同载体。
- "结构手术模式"（3P→4P 输入嵌入扩展 + preprocess 补元通道）已在 `training/metaref.py::expand_input_linears`
  实现并测试（test_metaref.py），作为**停放拉伸项**：启用条件=协变量模式 M1a 已 ≥ ν-only 且仍欲强化结构贡献。
- 真正 RefGroup（检索健康窗作 group attention 独立组成员，需自定义 group_ids 走 model.encode）同样停放；
  本封装以"检索健康窗的统计摘要并入 ν 协变量"近似实现其信息位。

分数输出：z'（21 分位惊讶，突发）、ν（参考统计偏离标量+向量，渐变，训练-free）、h_err（辅助头启用时）。
"""
import time
import numpy as np

from .l_forecast import chronos_available


class M1Wrapper:
    def __init__(self, cfg):
        self.cfg = cfg
        m1 = cfg.get("m1", {})
        self.metaref_on = bool(m1.get("metaref", True))
        self.lora_on = bool(m1.get("lora", False))
        self.lora_rank = int(m1.get("lora_rank", 8))
        self.type_on = bool(m1.get("type_cov", False))
        self.aux_on = bool(m1.get("aux", False))
        self.aux_ckpt = m1.get("aux_ckpt", None)
        self.W = cfg["window"]["W"]
        self.H = cfg["window"]["H"]
        self.batch = cfg["window"]["batch"]
        self.quantiles = m1.get("quantiles", [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
        self.pipe = None
        self._lora = []
        self.aux_head = None

    # ---------- 装载 ----------
    def load(self, model_path, device_map="cuda", n_channels=14):
        if not chronos_available():
            raise RuntimeError("chronos-forecasting/torch 不可用：pip install 'tsfm-acpe[l]'")
        from chronos import Chronos2Pipeline
        self.pipe = Chronos2Pipeline.from_pretrained(model_path, device_map=device_map)
        if self.lora_on:
            from ..training.metaref import inject_lora
            import torch as _t
            self._lora = inject_lora(self.pipe.model, rank=self.lora_rank)
            ckpt = self.cfg.get("m1", {}).get("lora_ckpt")
            if ckpt and __import__("os").path.exists(ckpt):
                sd = _t.load(ckpt, map_location="cpu")
                for w, a, b in zip(self._lora, sd["lora_A"], sd["lora_B"]):
                    w.lora_A.data.copy_(a.to(self.pipe.model.device))
                    w.lora_B.data.copy_(b.to(self.pipe.model.device))
                print(f"  LoRA checkpoint loaded: {ckpt}")
        if self.aux_on:
            from ..training.metaref import HealthContinuationHead
            import torch
            d = getattr(self.pipe.model.config, "d_model", 256)
            self.aux_head = HealthContinuationHead(d, n_channels)
            if self.aux_ckpt and __import__("os").path.exists(self.aux_ckpt):
                sd = torch.load(self.aux_ckpt, map_location="cpu")
                self.aux_head.load_state_dict(sd)
            self.aux_head.to(self.pipe.model.device)
        return self

    # ---------- ν（训练-free，直接算） ----------
    @staticmethod
    def nu_for_window(X_win, mu_ref, sd_ref):
        sd_ref = np.where(sd_ref > 1e-8, sd_ref, 1e-8)
        mu_w = X_win.mean(axis=0)
        sd_w = X_win.std(axis=0)
        vec = np.concatenate([(mu_w - mu_ref) / sd_ref, sd_w / sd_ref])
        return vec, float((mu_w - mu_ref).mean() / max(sd_ref.mean(), 1e-8))  # 标量=平均水平偏离

    # ---------- z'（协变量模式 MetaRef） ----------
    def _build_inputs(self, X, Wm, win_t, cov_names, mu_ref, sd_ref, type_ids):
        W = self.W
        sd_ref = np.where(sd_ref > 1e-8, sd_ref, 1e-8)
        inputs = []
        for t in win_t:
            sl = slice(t - W + 1, t + 1)
            target = X[sl].T.astype(np.float32)              # (C, T)
            covs = {c: Wm[sl, j].astype(np.float32) for j, c in enumerate(cov_names)}
            if self.metaref_on:
                # ν 协变量：逐时刻跨通道均值的参考条件化标准水平（1D, 长度=T=W）
                nu_series = ((X[sl] - mu_ref[None, :]) / sd_ref[None, :]).mean(axis=1).astype(np.float32)
                covs["_nu_ref"] = nu_series
            if self.type_on and type_ids is not None:
                # 类型作为 1D 协变量：用通道均值近似（parked: 真正类型嵌入需结构手术模式）
                covs["_type"] = np.full(X.shape[1] if False else W, float(type_ids.mean()), dtype=np.float32)
            inputs.append({"target": target, "past_covariates": covs})
        return inputs

    def _score_quantiles(self, inputs):
        import torch as _t
        q, mean = self.pipe.predict_quantiles(inputs, prediction_length=self.H,
                                              quantile_levels=self.quantiles, batch_size=self.batch)
        return np.stack([x.detach().cpu().numpy() if isinstance(x, _t.Tensor) else np.asarray(x) for x in q])

    def score_unit(self, X, Wm, win_t, cov_names, mu_ref, sd_ref, type_ids=None, log=print):
        """→ dict(rows, z_prime, nu_scalar, nu_vec, h_err?, ms_per_window)。

        rows = win_t + H（预测目标行，机内局部）；z_prime=(n_win,) top-k 均值惊讶；
        nu_scalar/nu_vec=(n_win,)/(n_win,2C)；h_err=(n_win,) 仅 aux_on。
        """
        t0 = time.time()
        inputs = self._build_inputs(X, Wm, win_t, cov_names, mu_ref, sd_ref, type_ids)
        q = self._score_quantiles(inputs)                  # (B, C, H, n_q)
        x_next = X[win_t + self.H]                          # (B, C)
        qlo, q50, qhi = q[:, :, 0, 0], q[:, :, 0, len(self.quantiles) // 2], q[:, :, 0, -1]
        s_norm = np.maximum(np.maximum(qlo - x_next, 0.0), x_next - qhi) / (qhi - qlo + 1e-8)
        topk = min(3, s_norm.shape[1])
        z_prime = np.sort(s_norm, axis=1)[:, -topk:].mean(axis=1)

        nu_vec = np.zeros((len(win_t), 2 * X.shape[1]))
        nu_scalar = np.zeros(len(win_t))
        for i, t in enumerate(win_t):
            v, s = self.nu_for_window(X[t - self.W + 1:t + 1], mu_ref, sd_ref)
            nu_vec[i], nu_scalar[i] = v, s

        out = dict(rows=win_t + self.H, z_prime=z_prime, nu_scalar=nu_scalar, nu_vec=nu_vec,
                   ms_per_window=(time.time() - t0) / max(len(win_t), 1) * 1000)
        if self.aux_on and self.aux_head is not None:
            out["h_err"] = self._compute_h_err(inputs)
        return out

    def _compute_h_err(self, inputs):
        import torch as _t
        from ..training.metaref import REG_INDEX
        embeds, _ = self.pipe.embed(inputs, batch_size=self.batch)
        h = []
        for emb in embeds:                                 # (n_variates, num_patches+2, d_model)
            reg = emb[:, REG_INDEX, :].mean(axis=0)         # 跨通道池化
            pred = self.aux_head(reg)
            # h_err = 预测 ν 与"当前窗 ν"的差（评分时无下一窗 ν_next，用 0 向量残差即预测幅度代理）
            h.append(float(pred.abs().mean().detach().cpu().numpy()))
        return np.array(h, dtype=np.float32)
