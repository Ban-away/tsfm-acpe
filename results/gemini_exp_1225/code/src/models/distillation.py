"""方案 E：多机型 TSFM 教师 -> 轻量纯物理 LPV-SSM 学生三元蒸馏与部署延迟基准。"""
from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hybrid_slow_fast import ConditionOnlyHeteroScaleHead
from .lpv_ssm import LPVSSMFastStream


class LightweightStudentSSM(nn.Module):
    """极轻量、确定性、零发散、边端 ECU 可部署的纯物理 LPV-SSM 学生网络。"""

    def __init__(
        self,
        n_states: int = 24,
        n_resp: int = 5,
        cdyn_dim: int = 56,
        teacher_state_dim: int = 32,
        b_min: float = 0.05,
    ) -> None:
        super().__init__()
        self.ssm = LPVSSMFastStream(n_cond=4, n_states=n_states, n_resp=n_resp, cond_hidden=48)
        self.scale_head = ConditionOnlyHeteroScaleHead(cdyn_dim=cdyn_dim, n_resp=n_resp, hidden=48, b_min=b_min)
        self.state_adapter = nn.Linear(n_states, teacher_state_dim, bias=False)

    def forward(self, u: torch.Tensor, c_dyn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred, s_last, _ = self.ssm(u)
        scale_b = self.scale_head(c_dyn)
        return pred, scale_b, s_last


class DistillationLoss(nn.Module):
    """三元蒸馏损失：任务 L1/NLL + 教师输出残差 + 隐状态对齐 + 异方差尺度对齐。"""

    def __init__(self, alpha: float = 0.5, state_w: float = 0.2, scale_w: float = 0.2) -> None:
        super().__init__()
        self.alpha = alpha
        self.state_w = state_w
        self.scale_w = scale_w

    def forward(
        self,
        y_true: torch.Tensor,
        pred_s: torch.Tensor,
        b_s: torch.Tensor,
        s_proj: torch.Tensor,
        pred_t: torch.Tensor,
        b_t: Optional[torch.Tensor],
        s_t: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # 任务异方差 Laplace NLL
        task_loss = (torch.abs(y_true - pred_s) / b_s + torch.log(2.0 * b_s)).mean()
        kd_pred = F.l1_loss(pred_s, pred_t.detach())
        kd_total = kd_pred
        if s_t is not None:
            kd_total = kd_total + self.state_w * F.mse_loss(s_proj, s_t.detach())
        if b_t is not None:
            kd_total = kd_total + self.scale_w * F.mse_loss(torch.log(b_s), torch.log(b_t.detach()))
        return (1.0 - self.alpha) * task_loss + self.alpha * kd_total


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    u_sample: torch.Tensor,
    cdyn_sample: torch.Tensor,
    n_warmup: int = 10,
    n_iters: int = 50,
    is_student: bool = True,
) -> Dict[str, float]:
    """实测参数量与单窗推理延迟（ms/window）。"""
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    dev = u_sample.device
    for _ in range(n_warmup):
        if is_student:
            model(u_sample, cdyn_sample)
        else:
            model(u_sample, cdyn_sample.new_zeros(u_sample.size(0), 8, 64), cdyn_sample)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        if is_student:
            model(u_sample, cdyn_sample)
        else:
            model(u_sample, cdyn_sample.new_zeros(u_sample.size(0), 8, 64), cdyn_sample)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    return {
        "n_params": float(n_params),
        "n_params_M": float(n_params) / 1e6,
        "batch_latency_ms": float(elapsed_ms),
        "per_window_ms": float(elapsed_ms / u_sample.size(0)),
    }
