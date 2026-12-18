# -*- coding: utf-8 -*-
"""
主配置消融共享库（2026-12-17 任务书 G1/G2/G3 新臂）。

设计原则：
  * 默认参数下与 p0_ncm.py 原内联实现逐位一致（legacy 路径不动）；
  * 新臂一次只改一个研究因素；
  * 仅依赖 torch/numpy，可在 CPU 上独立单元测试。

film_mode:
  full  — z' = z*(1+gamma(c)) + delta(c)，nn.Linear(cond_dim, lat*2)，PyTorch 默认初始化（与原主配置一致）
  scale — z' = z*(1+gamma(c))，nn.Linear(cond_dim, lat)，只生成缩放支路参数
  shift — z' = z + delta(c)，nn.Linear(cond_dim, lat)，只生成平移支路参数
  （单支路同样由工况向量经线性层生成，绝非固定常量；默认初始化，不做零初始化）

vae_mode:
  legacy        — 由 use_vae 决定：True 采样+KL；False z=mu 且 lv 置零
                  （注意：legacy noVAE 的 KL 项 = 0.5*||mu||^2，并非严格 0，这是历史口径）
  full          — 重参数化采样 + KL（等价 legacy use_vae=True）
  deterministic — z=mu，不采样；KL 权重严格为 0（不参与损失，to_logvar 保留用于后验分析但无梯度）
  sample_nokl   — 保留重参数化采样；KL 权重严格为 0（不参与损失）

input_norm:
  global    — 训练集全局统计量标准化（主配置）
  perwindow — 逐窗逐通道标准化 (x-mean_win)/(std_win+1e-6)，编码器内部仍为 IdentityNorm；
              逐窗统计量不恢复（评分在逐窗标准化空间进行）；工况向量仍用训练集全局统计量。
"""
import torch
import torch.nn as nn

FILM_MODES = ("full", "scale", "shift")
VAE_MODES = ("legacy", "full", "deterministic", "sample_nokl")
INPUT_NORMS = ("global", "perwindow")


class IdentityNorm(nn.Module):
    """与主线完全一致：恒等映射，返回 (x, (zeros_loc, ones_scale))。"""
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))

    def inverse(self, x, loc_scale):
        return x


def kl_divergence(mu, lv):
    """标准 VAE KL(q||N(0,I))，逐样本求和后批均值。与主线公式一致。"""
    return -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(dim=1).mean()


def effective_kl_weight(vae_mode, beta):
    """新严格臂 KL 权重必须为 0；legacy/full 保持 beta。"""
    if vae_mode in ("deterministic", "sample_nokl"):
        return 0.0
    return float(beta)


class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True, use_vae=True,
                 concat=False, film_mode="full", vae_mode="legacy", ns_out=None):
        super().__init__()
        if film_mode not in FILM_MODES:
            raise ValueError(f"film_mode must be one of {FILM_MODES}, got {film_mode}")
        if vae_mode not in VAE_MODES:
            raise ValueError(f"vae_mode must be one of {VAE_MODES}, got {vae_mode}")
        enc_dim = ns * dm
        self.use_vae = use_vae
        self.concat = concat
        self.film_mode = film_mode
        self.vae_mode = vae_mode
        self.ns_out = ns if ns_out is None else ns_out
        in_dim = enc_dim + (cond_dim if concat else 0)
        # 创建顺序与原实现一致，保证 legacy 路径 RNG 消耗逐位一致
        self.to_mu = nn.Linear(in_dim, lat)
        self.to_logvar = nn.Linear(in_dim, lat)
        if film_mode == "full":
            self.film = nn.Linear(cond_dim, lat * 2)   # 默认初始化（非零初始化）
        else:  # scale / shift：单支路，只生成该支路参数
            self.film = nn.Linear(cond_dim, lat)       # 默认初始化（非零初始化）
        self.use_film = use_film
        self.from_latent = nn.Linear(lat, self.ns_out * dm)
        self.recon = nn.Linear(dm, win)
        self.ns = ns
        self.dm = dm

    def film_param_count(self):
        return sum(p.numel() for p in self.film.parameters())

    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        if self.concat:
            flat = torch.cat([flat, cond], dim=-1)
        mu = self.to_mu(flat)
        lv = self.to_logvar(flat)
        if self.vae_mode == "deterministic":
            z = mu                                   # 不采样；lv 仅用于后验诊断
        elif self.vae_mode == "sample_nokl":
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        elif self.vae_mode == "full":
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        else:  # legacy：与原实现逐位一致
            if self.use_vae:
                z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
            else:
                z = mu
                lv = torch.zeros_like(lv)
        if self.use_film:
            if self.film_mode == "full":
                g, b = self.film(cond).chunk(2, dim=-1)
                z = z * (1 + g) + b
            elif self.film_mode == "scale":
                g = self.film(cond)
                z = z * (1 + g)
            else:  # shift
                b = self.film(cond)
                z = z + b
        h_dec = self.from_latent(z).reshape(B, self.ns_out, self.dm)
        return self.recon(h_dec), mu, lv


def standardize_window(xw, mode, mx=None, sx=None):
    """xw: (W, C) numpy 数组。global 用训练集全局统计量；perwindow 用本窗统计量。"""
    if mode == "global":
        if mx is None or sx is None:
            raise ValueError("global mode requires train-set mx/sx")
        return (xw - mx) / sx
    if mode == "perwindow":
        return (xw - xw.mean(axis=0)) / (xw.std(axis=0) + 1e-6)
    raise ValueError(f"unknown input_norm mode {mode}")


# ============================================================
# G4 调制位置臂（任务书§6）
# ============================================================
MOD_POSITIONS = ("latent", "input-concat", "repr-film", "output-residual")


def concat_condition_channels(sensor_ctx, cond_vec, win):
    """input-concat：传感 (C,W) torch 张量 + 工况 (cond_dim,) → (C+cond_dim, W)。
    工况窗内恒定（广播到时间轴），与传感窗口按同一时间区间配对，无未来信息。
    传感与工况均已各自标准化（传感全局/逐窗按 input_norm，工况训练集全局）。"""
    c = cond_vec.shape[0]
    cond_ch = cond_vec.unsqueeze(-1).expand(c, win)
    return torch.cat([sensor_ctx, cond_ch], dim=0)


class RepFiLM(nn.Module):
    """representation-FiLM：对编码器输出表征 h (B*ns, tokens, dm) 做逐通道仿射调制。
    h' = h*(1+γ(c)) + δ(c)，γ/δ ∈ R^dm，沿 token 与 series 广播。
    nn.Linear(cond_dim, dm*2) PyTorch 默认初始化（与主配置 FiLM 同口径）。"""
    def __init__(self, cond_dim, dm):
        super().__init__()
        self.film = nn.Linear(cond_dim, dm * 2)
        self.dm = dm

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, h, cond, ns):
        # cond (B, cond_dim) → 按 series 重复到 (B*ns, cond_dim)
        cond_rep = cond.repeat_interleave(ns, dim=0)
        g, b = self.film(cond_rep).chunk(2, dim=-1)
        return h * (1 + g.unsqueeze(1)) + b.unsqueeze(1)


class OutputResidual(nn.Module):
    """output-residual：解码输出叠加工况相关残差 xh' = xh + R(c)。
    R: nn.Linear(cond_dim, ns*win) 默认初始化，reshape (B, ns, win)。
    **作用于标准化输出空间**（主配置重构目标为全局标准化传感窗口），
    不是反标准化量测；评分仍在同一标准化空间。"""
    def __init__(self, cond_dim, ns, win):
        super().__init__()
        self.res = nn.Linear(cond_dim, ns * win)
        self.ns = ns
        self.win = win

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, xh, cond):
        B = xh.shape[0]
        return xh + self.res(cond).reshape(B, self.ns, self.win)
