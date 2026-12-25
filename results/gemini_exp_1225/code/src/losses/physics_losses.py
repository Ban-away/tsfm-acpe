"""物理引导损失与防混淆正则。"""
from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def heteroscedastic_laplace_nll(
    target: torch.Tensor,
    pred_mu: torch.Tensor,
    scale_b: torch.Tensor,
    log_b_reg: float = 0.01,
) -> torch.Tensor:
    """条件隔离异方差 Laplace 负对数似然（要求 scale_b 仅由条件特征 C_dyn 计算）。"""
    b = scale_b.clamp_min(1e-4)
    nll = torch.abs(target - pred_mu) / b + torch.log(2.0 * b)
    reg = log_b_reg * (torch.log(b) ** 2)
    return (nll + reg).mean()


def pinball_quantile_loss(
    target: torch.Tensor,
    pred_q: torch.Tensor,
    quantiles: torch.Tensor,
) -> torch.Tensor:
    """多分位回归 Pinball 损失（用于非对称瞬态包络对照）。"""
    err = target.unsqueeze(-1) - pred_q
    q = quantiles.view(1, 1, -1)
    return torch.maximum(q * err, (q - 1.0) * err).mean()


def rbf_hsic_loss(x: torch.Tensor, y: torch.Tensor, max_samples: int = 256) -> torch.Tensor:
    """RBF-HSIC 独立性惩罚（用于健康训练集内机龄去混淆与静态/动态正交解耦）。"""
    n = x.size(0)
    if n < 8:
        return x.new_tensor(0.0)
    if n > max_samples:
        idx = torch.randperm(n, device=x.device)[:max_samples]
        x, y = x[idx], y[idx]
        n = max_samples
    x = x.reshape(n, -1).float()
    y = y.reshape(n, -1).float()
    x = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True) + 1e-6)
    y = (y - y.mean(0, keepdim=True)) / (y.std(0, keepdim=True) + 1e-6)

    dx2 = torch.cdist(x, x, p=2).pow(2)
    dy2 = torch.cdist(y, y, p=2).pow(2)
    sx = torch.median(dx2.detach()).clamp_min(1e-3)
    sy = torch.median(dy2.detach()).clamp_min(1e-3)
    k = torch.exp(-dx2 / (2.0 * sx))
    l = torch.exp(-dy2 / (2.0 * sy))
    kc = k - k.mean(0, keepdim=True) - k.mean(1, keepdim=True) + k.mean()
    lc = l - l.mean(0, keepdim=True) - l.mean(1, keepdim=True) + l.mean()
    return (kc * lc).sum() / float((n - 1) ** 2)


def thermo_consistency_loss(pred_xs14: torch.Tensor, target_xs14: torch.Tensor) -> torch.Tensor:
    """气路温压趋势一致性辅助损失：约束重构误差同时匹配跨截面温升/压比差分关系。"""
    # X_s 索引：T24=0, T30=1, T48=2, T50=3, P2=5, P24=7, Ps30=8, P50=10
    pairs = [(1, 0), (3, 2), (8, 7), (10, 5)]
    base = F.l1_loss(pred_xs14, target_xs14)
    diff_terms = []
    for dn, up in pairs:
        dp = pred_xs14[:, dn] - pred_xs14[:, up]
        dt = target_xs14[:, dn] - target_xs14[:, up]
        diff_terms.append(F.l1_loss(dp, dt))
    return base + 0.1 * torch.stack(diff_terms).mean()


class PhysicsCompositeLoss(nn.Module):
    """主训练统一复合损失（按配置开关组合）。"""

    def __init__(
        self,
        use_hetero: bool = True,
        log_b_reg: float = 0.01,
        hsic_age_w: float = 0.0,
        hsic_static_dyn_w: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_hetero = use_hetero
        self.log_b_reg = log_b_reg
        self.hsic_age_w = hsic_age_w
        self.hsic_static_dyn_w = hsic_static_dyn_w

    def forward(
        self,
        target: torch.Tensor,
        pred_mu: torch.Tensor,
        scale_b: Optional[torch.Tensor] = None,
        s_last: Optional[torch.Tensor] = None,
        u_end: Optional[torch.Tensor] = None,
        age: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_hetero and scale_b is not None:
            loss = heteroscedastic_laplace_nll(target, pred_mu, scale_b, self.log_b_reg)
        else:
            loss = F.l1_loss(pred_mu, target)

        if self.hsic_age_w > 0.0 and age is not None:
            abs_res = torch.abs(target - pred_mu).mean(dim=1, keepdim=True)
            loss = loss + self.hsic_age_w * rbf_hsic_loss(abs_res, age.unsqueeze(-1))

        if self.hsic_static_dyn_w > 0.0 and s_last is not None and u_end is not None:
            loss = loss + self.hsic_static_dyn_w * rbf_hsic_loss(s_last, u_end)
        return loss
