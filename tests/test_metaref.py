# -*- coding: utf-8 -*-
"""MetaRef 组件单测：ν/meta 通道、夸张斜坡、零初始化扩展、LoRA 恒等与回退、辅助头、T1-lite dry-run。"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from tsfm_acpe.training import metaref as MR
from tsfm_acpe.training.t1_lite import dry_run


def test_nu_vector():
    mu_w = np.array([2.0, 0.0])
    sd_w = np.array([2.0, 1.0])
    mu_r = np.array([0.0, 0.0])
    sd_r = np.array([1.0, 0.5])
    nu = MR.nu_vector(mu_w, sd_w, mu_r, sd_r)
    assert np.allclose(nu, [2.0, 0.0, 2.0, 2.0])


def test_meta_series_reference_conditioned():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (90, 4)).astype(np.float32)
    mu_r, sd_r = X.mean(0), X.std(0)
    m0 = MR.meta_series(X, mu_r, sd_r).mean()
    m2 = MR.meta_series(X + 2 * sd_r[None, :], mu_r, sd_r).mean()
    assert abs(m0) < 0.1 and abs(m2 - 2.0) < 0.1   # 水平偏移存活于 meta 通道


def test_attach_meta_shape():
    X = np.random.default_rng(1).normal(0, 1, (90, 14)).astype(np.float32)
    Xe = MR.attach_meta(X, X[:30].mean(0), X[:30].std(0))
    assert Xe.shape == (90, 15)


def test_ramp_rates():
    aug = MR.RampAugmentor(base_rate_per_step=1e-3)
    X2 = np.random.default_rng(2).normal(0, 2, (100, 3)).astype(np.float32)
    sd = X2.std(0)
    for mult in MR.RATE_MULTIPLIERS:
        Y2 = aug.apply(X2, mult)
        drift = (Y2[-1] - Y2[0]) - (X2[-1] - X2[0])
        assert np.allclose(drift / 99, 1e-3 * mult * sd, rtol=1e-3)
    Xc = np.ones((50, 2), np.float32)   # sd=0 → EPS 保护，不炸
    assert np.isfinite(aug.apply(Xc, 100.0)).all()


def test_expand_zero_init_equivalence():
    blk = nn.Sequential()
    lin1 = nn.Linear(6, 8)
    lin2 = nn.Linear(8, 4)
    lin3 = nn.Linear(6, 4)   # residual 路（in=6）
    m = nn.ModuleDict({"hidden": lin1, "out": lin2, "res": lin3})
    n = MR.expand_input_linears(m, old_in=6, extra=2)
    assert n == 2
    x6 = torch.randn(5, 6)
    x8 = torch.cat([x6, torch.zeros(5, 2)], dim=-1)
    assert torch.allclose(m["hidden"](x8), lin1(x6), atol=1e-6)
    assert torch.allclose(m["res"](x8), lin3(x6), atol=1e-6)
    # 零 meta 输入 → 新列梯度为 0（恒等起点不扰动静态行为）
    loss = m["hidden"](x8).sum()
    loss.backward()
    assert m["hidden"].weight.grad[:, 6:].abs().sum() == 0
    # 非零 meta 输入 → 新列梯度可学
    m["hidden"].zero_grad()
    x8m = torch.cat([x6, torch.full((5, 2), 0.7)], dim=-1)
    m["hidden"](x8m).sum().backward()
    assert m["hidden"].weight.grad[:, 6:].abs().sum() > 0


def test_lora_identity_delta_unwrap():
    base = nn.Linear(10, 6)
    with torch.no_grad():
        base.weight.copy_(torch.randn(6, 10) * 0.1)
    model = nn.ModuleDict({"proj": base})
    x = torch.randn(4, 10)
    y0 = model["proj"](x)
    ws = MR.inject_lora(model, rank=4, name_filter=lambda n, m: True)
    assert len(ws) == 1
    assert torch.allclose(model["proj"](x), y0, atol=1e-6)      # 恒等起点
    with torch.no_grad():
        ws[0].lora_B.copy_(torch.randn(6, 4) * 0.1)
    assert not torch.allclose(model["proj"](x), y0)              # delta 生效
    assert MR.unwrap_lora(model) == 1
    assert torch.allclose(model["proj"](x), y0, atol=1e-6)       # 精确回退 M0


def test_aux_head():
    head = MR.HealthContinuationHead(32, 14)
    emb = torch.randn(6, 32)
    nu = torch.randn(6, 28)
    pred = head(emb)
    assert pred.shape == (6, 28)
    loss = head.loss(pred, nu)
    assert torch.isfinite(loss)
    loss.backward()
    assert head.fc.weight.grad is not None
    e = head.h_err(pred, nu)
    assert e.shape == (6,) and (e >= 0).all()


def test_t1_lite_dry_run():
    r = dry_run(steps=3)
    assert r["finite"] and r["grad_ok"]
