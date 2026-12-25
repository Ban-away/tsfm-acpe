"""严格公平基线集合（防止“只打软靶子”）。

包含：
1. LagMLPBaseline:         与动态模型同输入（C_dyn 或 C_dyn+F_xs）的强 MLP；
2. DilatedTCNBaseline:     无大模型 1Hz 扩张卷积（直接吃 ΔU 4×128）；
3. CNNAEBaseline:          论文第 5 章曾击败 Chronos-FRD（AGTF30 20/23）的强重构对手；
4. FullZeroAdapterBaseline: 复现 stage5_1224 最强基线 full-zero（可开关亚 patch D 以实锤败因！）；
5. CrossSensorBaseline:    复现 c2 同输入（W4+X_s14 滞后差）的纯非大模型 Ridge/MLP 对照；
6. E8OrigUnifiedHead:      原论文 Chronos-FRD 检测头（VAE + 640 参数 FiLM + 解码器）。
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LagMLPBaseline(nn.Module):
    def __init__(self, in_dim: int = 56, hidden: int = 128, n_resp: int = 5, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_resp),
        )

    def forward(self, c_dyn: torch.Tensor) -> torch.Tensor:
        return self.net(c_dyn)


class DilatedTCNBaseline(nn.Module):
    def __init__(self, n_cond: int = 4, channels: int = 32, n_resp: int = 5, cdyn_dim: int = 56) -> None:
        super().__init__()
        layers = []
        for i in range(7):  # 感受野 1 + sum(2^i) = 128
            layers.extend([
                nn.Conv1d(n_cond if i == 0 else channels, channels, kernel_size=2, dilation=2 ** i),
                nn.SiLU(),
            ])
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(channels + cdyn_dim, 64),
            nn.SiLU(),
            nn.Linear(64, n_resp),
        )

    def forward(self, u: torch.Tensor, c_dyn: torch.Tensor) -> torch.Tensor:
        du = u - u[:, :, -1:]
        feat = self.conv(du).squeeze(-1)
        return self.head(torch.cat([feat, c_dyn], dim=1))


class CNNAEBaseline(nn.Module):
    """强卷积自编码器基线（14 或 5 通道序列重构，用于与 E8-Orig / 主推模型公平对比）。"""

    def __init__(self, n_channels: int = 5, seq_len: int = 128, latent_dim: int = 64) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.enc = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        flat_len = 64 * (seq_len // 8)
        self.to_z = nn.Linear(flat_len, latent_dim)
        self.from_z = nn.Linear(latent_dim, flat_len)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(32, n_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        z = self.to_z(h.flatten(1))
        hd = self.from_z(z).reshape_as(h)
        out = self.dec(hd)
        if out.size(-1) != self.seq_len:
            out = F.interpolate(out, size=self.seq_len, mode="linear", align_corners=False)
        return out


class FullZeroAdapterBaseline(nn.Module):
    """复现 stage5_1224 最强外接恒定参照模型 full-zero，增加 use_subpatch_d 开关以隔离亚 patch 效应。"""

    def __init__(self, tsfm_dim: int = 32, n_resp: int = 5, use_subpatch_d: bool = True) -> None:
        super().__init__()
        self.use_subpatch_d = use_subpatch_d
        self.head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, n_resp))
        self.k = nn.Linear(tsfm_dim * 4, 32)
        self.v = nn.Linear(tsfm_dim * 4, 32)
        self.r = nn.Parameter(torch.randn(5, 32) * 0.2)
        self.q = nn.Linear(4, 32)
        self.tau = nn.Linear(4, 20)
        self.sub = nn.Linear(64, tsfm_dim * 4, bias=False) if use_subpatch_d else None
        self.mix = nn.Linear(160, 64, bias=False)
        self.register_buffer("center", torch.zeros(1, 4, 8, tsfm_dim))

    def _run(self, z: torch.Tensor, x32: torch.Tensor, d: Optional[torch.Tensor]) -> torch.Tensor:
        b = len(x32)
        h = z[:, :, :8].transpose(1, 2).reshape(b, 8, -1)
        if d is not None and self.sub is not None:
            h = h + self.sub(d)
        q = (self.r[None] + self.q(x32[:, :4])[:, None, :]).reshape(b, 5, 4, 8).transpose(1, 2)
        k = self.k(h).reshape(b, 8, 4, 8).transpose(1, 2)
        v = self.v(h).reshape(b, 8, 4, 8).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / (8.0 ** 0.5)
        tau = 1.0 + F.softplus(self.tau(x32[:, :4]).view(b, 4, 5, 1)) * 3.0
        logits = logits + torch.arange(-7, 1, device=x32.device, dtype=x32.dtype) / tau
        a = (logits.softmax(-1) @ v).reshape(b, -1)
        return self.head(torch.cat([self.mix(a), x32], dim=1))

    def forward(self, z: torch.Tensor, x32: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        out = self._run(z, x32, d if self.use_subpatch_d else None)
        x0 = torch.cat([x32[:, :4], torch.zeros_like(x32[:, 4:])], dim=1)
        ref = self._run(self.center.expand(len(x32), -1, -1, -1), x0, None)
        return out - ref


class E8OrigUnifiedHead(nn.Module):
    """论文原方案 Chronos-FRD 检测头：VAE（L=64）+ 4 维工况 FiLM（640 参数）+ 解码器。"""

    def __init__(self, in_dim: int, n_channels: int = 5, seq_len: int = 128, latent_dim: int = 64, cond_dim: int = 4) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)
        self.film = nn.Linear(cond_dim, latent_dim * 2)  # 640 params when L=64, cond=4
        self.dec_proj = nn.Linear(latent_dim, n_channels * 32)
        self.dec_out = nn.Linear(32, seq_len)

    def forward(self, h_flat: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.fc_mu(h_flat)
        logvar = self.fc_logvar(h_flat).clamp(-20.0, 20.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        gamma, delta = self.film(cond).chunk(2, dim=-1)
        zp = z * (1.0 + gamma) + delta
        hd = self.dec_proj(zp).reshape(len(h_flat), self.n_channels, 32)
        recon = self.dec_out(hd)
        return recon, mu, logvar


def fit_cross_sensor_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    masks: np.ndarray,
    alpha: float = 1e-2,
) -> np.ndarray:
    """严格同 c2 输入的闭式岭回归对照（逐目标 mask 自身与代理组）。

    Args:
        x_tr, x_ev: (N, D) 标准化的 W4 + X_s14 滞后差展平特征
        y_tr:       (N, 5) 目标动态残差（sy 归一）
        masks:      bool (5, D)，True 表示预测目标 r 时允许使用的列
    """
    preds = np.zeros((len(x_ev), y_tr.shape[1]), dtype=np.float64)
    for r in range(y_tr.shape[1]):
        cols = masks[r]
        m = np.hstack([np.ones((len(x_tr), 1)), x_tr[:, cols].astype(np.float64)])
        me = np.hstack([np.ones((len(x_ev), 1)), x_ev[:, cols].astype(np.float64)])
        reg = np.eye(m.shape[1], dtype=np.float64) * alpha
        reg[0, 0] = 0.0
        w = np.linalg.solve(m.T @ m + reg, m.T @ y_tr[:, r].astype(np.float64))
        preds[:, r] = me @ w
    return preds.astype(np.float32)
