# -*- coding: utf-8 -*-
"""MetaRef：参考条件化 meta 通道 + 健康延续辅助头 + LoRA 注入 + 夸张斜坡课程（V5 终版 + ADR-0011 修复）。

设计要点：
- meta 通道在归一化**之后**拼接（信息总线原则）：参考条件化统计不被实例归一化删除；
- 输入嵌入扩展零初始化 → init 时 M1 ≡ Chronos-2（恒等起点）；
- LoRA B 矩阵零初始化 → 恒等起点、delta 可拔除；
- 夸张斜坡课程（×{10,100,1000}）给 pinball 对 meta 通道的梯度压力（真实速率斜坡在 horizon 内不可见）；
- 健康延续辅助头：REG 嵌入 → 下一窗 ν 向量（自监督），产出 h_err 分数流。
"""
import re

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-8
RATE_MULTIPLIERS = (10.0, 100.0, 1000.0)   # 夸张斜坡课程倍率（ADR-0011 修复1）
REG_INDEX = -2   # embed() 返回 (n_variates, num_patches+2, d_model)：序列=[context_patches..., REG, masked-output]；
                 # 源码确认（model.py:604 REG 拼在 context 后、622 future 拼在 REG 后）→ REG=倒数第二=-2；
                 # scripts/probe_reg.py::source_probe 已本地验证，embed_probe 服务器交叉确认形状。


# ---------------- 参考条件化统计（ν / meta 通道） ----------------
def window_stats(X):
    """X (T,C) → (mu (C,), sd (C,))"""
    return X.mean(axis=0), X.std(axis=0)


def nu_vector(mu_win, sd_win, mu_ref, sd_ref):
    """ν = [(μ_win−μ_ref)/σ_ref, σ_win/σ_ref]（2C 维，参考条件化、归一化免疫）"""
    sd_ref = np.where(sd_ref > EPS, sd_ref, EPS)
    return np.concatenate([(mu_win - mu_ref) / sd_ref, sd_win / sd_ref])


def meta_series(X, mu_ref, sd_ref):
    """第 4 patch 通道：逐时刻参考条件化标准水平 m_t = mean_d (x_td − μ_ref_d)/σ_ref_d（T,）"""
    sd_ref = np.where(sd_ref > EPS, sd_ref, EPS)
    return ((X - mu_ref[None, :]) / sd_ref[None, :]).mean(axis=1)


def attach_meta(X, mu_ref, sd_ref):
    """X (T,C) → (T,C+1)，末列=meta 通道"""
    return np.concatenate([X, meta_series(X, mu_ref, sd_ref)[:, None]], axis=1)


# ---------------- 夸张斜坡课程（ADR-0011 修复1） ----------------
class RampAugmentor:
    """对健康窗施加水平/尺度斜坡调制；速率=base_rate_per_step×mult。"""

    def __init__(self, base_rate_per_step, multipliers=RATE_MULTIPLIERS, seed=0):
        self.base = float(base_rate_per_step)
        self.multipliers = tuple(multipliers)
        self.seed = seed

    def apply(self, X, mult, mode="level"):
        X2 = X.astype(np.float64).copy()
        T, C = X2.shape
        t = np.arange(T, dtype=np.float64)
        sd = X2.std(axis=0) + EPS
        rate = self.base * mult
        if mode in ("level", "both"):
            X2 += (t[:, None] * rate) * sd[None, :]          # 水平斜坡（σ 单位/步）
        if mode in ("scale", "both"):
            X2 *= (1.0 + t[:, None] * rate * 0.1)            # 尺度慢漂
        return X2.astype(np.float32)


# ---------------- 健康延续辅助头（ADR-0011 修复2） ----------------
class HealthContinuationHead(nn.Module):
    """REG 嵌入 → 下一窗 ν 向量（2C）。h_err = 预测不一致（Huber 残差）。"""

    def __init__(self, d_model, n_channels):
        super().__init__()
        self.fc = nn.Linear(d_model, 2 * n_channels)

    def forward(self, reg_embed):
        return self.fc(reg_embed)

    @staticmethod
    def loss(pred, nu_next):
        return torch.nn.functional.huber_loss(pred, nu_next, delta=1.0)

    @staticmethod
    def h_err(pred, nu_next):
        """逐窗 h_err 分数 = |pred − nu_next| 的均值（水平半+尺度半加权同权）"""
        with torch.no_grad():
            return (pred - nu_next).abs().mean(dim=-1)


# ---------------- 输入嵌入零初始化扩展 ----------------
def expand_input_linears(module, old_in, extra):
    """对 module 内所有 in_features==old_in 的 Linear（ResidualBlock 的 hidden+residual）
    扩展 in_features+=extra，新列权重零初始化 → 恒等起点。返回替换个数。"""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.in_features == old_in:
            new = nn.Linear(old_in + extra, child.out_features, bias=child.bias is not None)
            with torch.no_grad():
                new.weight[:, :old_in].copy_(child.weight)
                new.weight[:, old_in:].zero_()
                if child.bias is not None:
                    new.bias.copy_(child.bias)
            setattr(module, name, new)
            replaced += 1
    return replaced


# ---------------- LoRA（零初始化 B，可拔除 delta） ----------------
_DEFAULT_TARGET = re.compile(r"\.(q|k|v|o|wi|wo)$")


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, scaling=1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.scaling = rank, scaling
        in_f, out_f = base.in_features, base.out_features
        device = next(base.parameters()).device  # 与 base 同设备
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=device))   # 零初始化 → 恒等起点

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling


def inject_lora(model, rank=8, name_filter=None):
    """对匹配 Linear 注入 LoRA（默认注意力/FFN 投影）。返回 wrapper 列表。"""
    targets = []
    for pname, parent in model.named_modules():
        for cname, child in parent.named_children():
            full = f"{pname}.{cname}" if pname else cname
            hit = name_filter(full, child) if name_filter else bool(_DEFAULT_TARGET.search(full))
            if isinstance(child, nn.Linear) and hit:
                targets.append((parent, cname, child))
    wrappers = []
    for parent, cname, child in targets:
        w = LoRALinear(child, rank=rank)
        setattr(parent, cname, w)
        wrappers.append(w)
    return wrappers


def unwrap_lora(model):
    """拔除全部 LoRA delta → 精确回退 M0。"""
    n = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.base)
                n += 1
    return n
