# -*- coding: utf-8 -*-
"""M1Wrapper 单测：FakePipe 验证 z'/ν/h_err 装配 + train() 训练循环（mock）。"""
import numpy as np
import pytest
import torch

from tsfm_acpe.config import load_config
from tsfm_acpe.branches.m1_model import M1Wrapper
from tsfm_acpe.training.metaref import LoRALinear
from tsfm_acpe.training.t1_lite import train


class FakePipe:
    """模拟 Chronos2Pipeline：predict_quantiles 返回 list[B] of (C,H,n_q)；embed 返回 list[B] of (C,P+2,d)。"""
    def __init__(self, C=14, H=1, n_q=13, d=32, patches=5):
        self.C, self.H, self.n_q, self.d, self.patches = C, H, n_q, d, patches
        self.model = type("M", (), {"device": torch.device("cpu"),
                                    "config": type("C", (), {"d_model": d})()})()

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size):
        B = len(inputs)
        q = [torch.randn(self.C, prediction_length, len(quantile_levels)) for _ in range(B)]
        mean = [torch.randn(self.C, prediction_length) for _ in range(B)]
        return q, mean

    def embed(self, inputs, batch_size=8):
        B = len(inputs)
        return [torch.randn(self.C, self.patches + 2, self.d) for _ in range(B)], [(torch.zeros(self.C), torch.ones(self.C)) for _ in range(B)]


def _cfg(**m1_overrides):
    c = load_config(None, {"data.kind": "ncmapss", "data.dataset": "SYN", "window.W": 90, "window.H": 1,
                           "m1.enabled": True, **m1_overrides})
    return c


def test_m1_score_shapes_and_nu():
    cfg = _cfg(**{"m1.metaref": True, "m1.lora": False, "m1.aux": False})
    m1 = M1Wrapper(cfg)
    m1.pipe = FakePipe(C=14, n_q=len(m1.quantiles))
    rng = np.random.default_rng(0)
    X = rng.normal(50, 2, (500, 14)).astype(np.float32)
    Wm = rng.normal(0, 1, (500, 3)).astype(np.float32)
    mu_ref, sd_ref = X[:90].mean(0), X[:90].std(0)
    wt = np.array([89, 179, 269])
    out = m1.score_unit(X, Wm, wt, ["a", "b", "c"], mu_ref, sd_ref)
    assert out["z_prime"].shape == (3,)
    assert out["nu_scalar"].shape == (3,)
    assert out["nu_vec"].shape == (3, 28)
    assert out["rows"][0] == wt[0] + 1
    assert "h_err" not in out
    # ν 直接计算对照
    v, s = M1Wrapper.nu_for_window(X[89 - 89:90], mu_ref, sd_ref)
    assert np.allclose(out["nu_vec"][0], v, atol=1e-5)
    assert abs(out["nu_scalar"][0] - s) < 1e-5


def test_m1_aux_h_err():
    cfg = _cfg(**{"m1.metaref": True, "m1.lora": False, "m1.aux": True})
    m1 = M1Wrapper(cfg)
    m1.pipe = FakePipe(C=14, n_q=len(m1.quantiles))
    from tsfm_acpe.training.metaref import HealthContinuationHead
    m1.aux_head = HealthContinuationHead(32, 14)
    X = np.random.default_rng(1).normal(0, 1, (500, 14)).astype(np.float32)
    Wm = np.zeros((500, 3), np.float32)
    wt = np.array([89, 179])
    out = m1.score_unit(X, Wm, wt, ["a", "b", "c"], X[:90].mean(0), X[:90].std(0))
    assert out["h_err"].shape == (2,) and (out["h_err"] >= 0).all()


def test_m1_type_covariate_path():
    cfg = _cfg(**{"m1.metaref": True, "m1.type_cov": True})
    m1 = M1Wrapper(cfg)
    m1.pipe = FakePipe(C=14, n_q=len(m1.quantiles))
    X = np.random.default_rng(2).normal(0, 1, (500, 14)).astype(np.float32)
    inputs = m1._build_inputs(X, np.zeros((500, 3), np.float32), [89], ["a"],
                              X[:90].mean(0), X[:90].std(0),
                              type_ids=np.arange(14, dtype=np.float32))
    assert "_type" in inputs[0]["past_covariates"] and "_nu_ref" in inputs[0]["past_covariates"]


def test_t1_train_step_mock():
    """train() 循环：fake LoRA 参数 + fake forward_loss → 参数更新、history 记录。"""
    cfg = _cfg(**{"m1.lora": True})
    m1 = M1Wrapper(cfg)
    base = torch.nn.Linear(10, 6)
    m1._lora = [LoRALinear(base, rank=4)]
    m1.aux_head = None
    assert torch.allclose(m1._lora[0].lora_B, torch.zeros(6, 4))   # 零初始化

    def forward_loss_fn(batch):
        w = m1._lora[0]
        return ((w.lora_B + 1.0).sum()) ** 2   # B=0 → loss=36，grad w.r.t. B=12>0 → B 更新

    corpus = [dict(X_ext=np.zeros((90, 14), np.float32), nu_now=np.zeros(28),
                   nu_next=np.zeros(28), mult=0.0) for _ in range(4)]
    hist = train(m1, corpus, forward_loss_fn=forward_loss_fn, epochs=2, batch_size=2, val_fn=lambda m: 1.0)
    assert len(hist) == 2
    assert hist[0]["train_loss"] > 0
    assert not torch.allclose(m1._lora[0].lora_B, torch.zeros(6, 4))   # 参数已更新


def test_t1_train_no_params():
    """协变量模式无 LoRA/aux → train() 直接返回（无可训参数）。"""
    cfg = _cfg(**{"m1.metaref": True, "m1.lora": False, "m1.aux": False})
    m1 = M1Wrapper(cfg)
    m1._lora = []
    m1.aux_head = None
    hist = train(m1, [], forward_loss_fn=lambda b: torch.tensor(0.0), epochs=1)
    assert "无可训参数" in hist[0].get("note", "")
