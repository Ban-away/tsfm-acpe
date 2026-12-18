# -*- coding: utf-8 -*-
"""G4 调制位置臂单元测试（任务书§6，CPU 可运行）。
覆盖：input-concat 拼接/通道数/窗内恒定、ns_out 重构形状、RepFiLM 公式/默认初始化/参数量、
OutputResidual 公式/参数量/标准化空间、梯度通路、legacy 回归（ns_out=None 逐位一致）。"""
import os, sys, unittest
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "scripts", "three_state_c0"))
from ablation_lib import (UnifiedHead, RepFiLM, OutputResidual,
                          concat_condition_channels, MOD_POSITIONS)

NS, DM, WIN, LAT, CDIM, DROP = 3, 16, 12, 8, 4, 0.2


def build(seed=42, **kw):
    torch.manual_seed(seed)
    return UnifiedHead(NS, DM, WIN, LAT, CDIM, DROP, **kw)


class TestInputConcat(unittest.TestCase):
    def test_concat_shape_and_constancy(self):
        sensor = torch.randn(14, WIN)
        cond = torch.randn(CDIM)
        out = concat_condition_channels(sensor, cond, WIN)
        self.assertEqual(tuple(out.shape), (14 + CDIM, WIN))
        self.assertTrue(torch.equal(out[:14], sensor))
        for k in range(CDIM):
            self.assertTrue(torch.equal(out[14 + k], cond[k].expand(WIN)),
                            "工况通道必须窗内恒定")

    def test_ns_out_recon_shape(self):
        torch.manual_seed(0)
        head = UnifiedHead(18, DM, WIN, LAT, CDIM, DROP, use_film=False, ns_out=14)
        self.assertEqual(head.to_mu.in_features, 18 * DM)
        self.assertEqual(head.from_latent.out_features, 14 * DM)
        h = torch.randn(5 * 18, 8, DM); cond = torch.randn(5, CDIM)
        xh, mu, lv = head(h, cond)
        self.assertEqual(tuple(xh.shape), (5, 14, WIN), "重构目标须为14传感通道")

    def test_ns_out_none_legacy_identical(self):
        a = build(seed=7)
        b = build(seed=7, ns_out=None)
        for k in a.state_dict():
            self.assertTrue(torch.equal(a.state_dict()[k], b.state_dict()[k]))
        h = torch.randn(5 * NS, 8, DM); cond = torch.randn(5, CDIM)
        torch.manual_seed(3); oa = a(h, cond)
        torch.manual_seed(3); ob = b(h, cond)
        for x, y in zip(oa, ob):
            self.assertTrue(torch.equal(x, y))


class TestRepFiLM(unittest.TestCase):
    def test_formula_and_broadcast(self):
        torch.manual_seed(1)
        m = RepFiLM(CDIM, DM)
        B, ns, tokens = 4, NS, 8
        h = torch.randn(B * ns, tokens, DM)
        cond = torch.randn(B, CDIM)
        out = m(h, cond, ns)
        cond_rep = cond.repeat_interleave(ns, dim=0)
        g, b = m.film(cond_rep).chunk(2, dim=-1)
        ref = h * (1 + g.unsqueeze(1)) + b.unsqueeze(1)
        self.assertTrue(torch.equal(out, ref))
        # 同一样本不同 series 的调制参数相同
        self.assertTrue(torch.equal(out[0], h[0] * (1 + g[0].unsqueeze(0)) + b[0].unsqueeze(0)))

    def test_default_init_and_params(self):
        torch.manual_seed(2)
        m = RepFiLM(CDIM, DM)
        self.assertGreater(m.film.weight.abs().sum().item(), 0.0)
        self.assertGreater(m.film.bias.abs().sum().item(), 0.0)
        self.assertEqual(m.param_count(), CDIM * 2 * DM + 2 * DM)
        torch.manual_seed(2)
        ref = nn.Linear(CDIM, DM * 2)
        self.assertTrue(torch.equal(m.film.weight, ref.weight))

    def test_gradient_path(self):
        m = RepFiLM(CDIM, DM)
        head = build(use_film=False)
        h = torch.randn(2 * NS, 8, DM, requires_grad=True)
        cond = torch.randn(2, CDIM)
        xh, _, _ = head(m(h, cond, NS), cond)
        xh.sum().backward()
        self.assertIsNotNone(m.film.weight.grad)
        self.assertGreater(m.film.weight.grad.abs().sum().item(), 0.0)


class TestOutputResidual(unittest.TestCase):
    def test_formula_and_params(self):
        torch.manual_seed(3)
        m = OutputResidual(CDIM, NS, WIN)
        xh = torch.randn(4, NS, WIN)
        cond = torch.randn(4, CDIM)
        out = m(xh, cond)
        ref = xh + m.res(cond).reshape(4, NS, WIN)
        self.assertTrue(torch.equal(out, ref))
        self.assertEqual(m.param_count(), CDIM * NS * WIN + NS * WIN)
        self.assertGreater(m.res.weight.abs().sum().item(), 0.0)
        self.assertGreater(m.res.bias.abs().sum().item(), 0.0)

    def test_gradient_path(self):
        m = OutputResidual(CDIM, NS, WIN)
        head = build(use_film=False)
        h = torch.randn(2 * NS, 8, DM)
        cond = torch.randn(2, CDIM)
        xh, _, _ = head(h, cond)
        loss = m(xh, cond).sum()
        loss.backward()
        self.assertIsNotNone(m.res.weight.grad)
        self.assertGreater(m.res.weight.grad.abs().sum().item(), 0.0)

    def test_seed_reproducibility(self):
        torch.manual_seed(9); a = OutputResidual(CDIM, NS, WIN)
        torch.manual_seed(9); b = OutputResidual(CDIM, NS, WIN)
        for k in a.state_dict():
            self.assertTrue(torch.equal(a.state_dict()[k], b.state_dict()[k]))


class TestMeta(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(MOD_POSITIONS, ("latent", "input-concat", "repr-film", "output-residual"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
