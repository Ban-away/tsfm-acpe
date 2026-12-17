# -*- coding: utf-8 -*-
"""
主配置消融新臂单元测试（任务书 t1，CPU 可运行）。
覆盖：
  G1 --film-mode scale/shift：公式、默认初始化（非零初始化）、单支路参数量、不生成另一支路参数
  G2 --vae-mode deterministic/sample_nokl：z=mu 不采样 / 采样保留、KL 权重严格 0、KL 不连入损失图
  G3 --input-norm perwindow：逐窗标准化 + IdentityNorm
  回归：legacy 路径与原内联实现逐位一致（state_dict 与 forward 输出）
运行：/root/miniconda3/bin/python -m unittest test_ablation_arms -v
"""
import os, sys, unittest
import torch
import torch.nn as nn
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "scripts", "three_state_c0"))
from ablation_lib import (IdentityNorm, UnifiedHead, kl_divergence,
                          effective_kl_weight, standardize_window)

NS, DM, WIN, LAT, CDIM, DROP = 3, 16, 12, 8, 4, 0.2


class LegacyHead(nn.Module):
    """原 p0_ncm.py 内联 UnifiedHead 的逐字拷贝（回归基准）。"""
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True, use_vae=True, concat=False):
        super().__init__()
        enc_dim = ns * dm
        self.use_vae = use_vae; self.concat = concat
        in_dim = enc_dim + (cond_dim if concat else 0)
        self.to_mu = nn.Linear(in_dim, lat)
        self.to_logvar = nn.Linear(in_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.use_film = use_film
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm

    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        if self.concat:
            flat = torch.cat([flat, cond], dim=-1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        if self.use_vae:
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        else:
            z = mu; lv = torch.zeros_like(lv)
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv


def make_inputs(B=5, tokens=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(B * NS, tokens, DM, generator=g)
    cond = torch.randn(B, CDIM, generator=g)
    return h, cond


def build(cls, seed=42, **kw):
    torch.manual_seed(seed)
    return cls(NS, DM, WIN, LAT, CDIM, DROP, **kw)


class TestLegacyRegression(unittest.TestCase):
    def test_state_dict_and_forward_bitwise(self):
        for use_film in (True, False):
            for use_vae in (True, False):
                for concat in (False, True):
                    kw = dict(use_film=use_film, use_vae=use_vae, concat=concat)
                    old = build(LegacyHead, **kw)
                    new = build(UnifiedHead, **kw)
                    sd_o, sd_n = old.state_dict(), new.state_dict()
                    self.assertEqual(set(sd_o), set(sd_n))
                    for k in sd_o:
                        self.assertTrue(torch.equal(sd_o[k], sd_n[k]), f"weight {k} differs")
                    h, c = make_inputs()
                    torch.manual_seed(7); o = old(h, c)
                    torch.manual_seed(7); n = new(h, c)
                    for a, b in zip(o, n):
                        self.assertTrue(torch.equal(a, b), f"forward differs ({kw})")

    def test_vae_full_equals_legacy_sampling(self):
        old = build(LegacyHead, use_vae=True)
        new = build(UnifiedHead, use_vae=True, vae_mode="full")
        h, c = make_inputs()
        torch.manual_seed(7); o = old(h, c)
        torch.manual_seed(7); n = new(h, c)
        for a, b in zip(o, n):
            self.assertTrue(torch.equal(a, b))


class TestFilmBranches(unittest.TestCase):
    def test_param_shapes_single_branch(self):
        full = build(UnifiedHead, film_mode="full")
        scale = build(UnifiedHead, film_mode="scale")
        shift = build(UnifiedHead, film_mode="shift")
        self.assertEqual(full.film.out_features, 2 * LAT)
        self.assertEqual(scale.film.out_features, LAT)
        self.assertEqual(shift.film.out_features, LAT)
        self.assertEqual(full.film_param_count(), CDIM * 2 * LAT + 2 * LAT)
        self.assertEqual(scale.film_param_count(), CDIM * LAT + LAT)
        self.assertEqual(shift.film_param_count(), CDIM * LAT + LAT)
        # 单支路臂只有一个 film 线性层，不存在另一支路的参数
        for m in (scale, shift):
            linears = [n for n, mod in m.named_modules() if isinstance(mod, nn.Linear)]
            self.assertEqual(sorted(linears),
                             sorted(["to_mu", "to_logvar", "film", "from_latent", "recon"]))

    def test_default_init_not_zero(self):
        for mode in ("full", "scale", "shift"):
            head = build(UnifiedHead, film_mode=mode)
            self.assertGreater(head.film.weight.abs().sum().item(), 0.0,
                               f"{mode}: film 权重全零（被零初始化）")
            self.assertGreater(head.film.bias.abs().sum().item(), 0.0,
                               f"{mode}: film 偏置全零（被零初始化）")
            # 与 PyTorch 默认初始化逐位一致：按相同顺序消耗 RNG 后独立构造 nn.Linear
            torch.manual_seed(42)
            _ = nn.Linear(NS * DM, LAT)      # to_mu
            _ = nn.Linear(NS * DM, LAT)      # to_logvar
            ref = nn.Linear(CDIM, 2 * LAT if mode == "full" else LAT)
            self.assertTrue(torch.equal(head.film.weight, ref.weight), mode)
            self.assertTrue(torch.equal(head.film.bias, ref.bias), mode)

    def test_modulation_formulas(self):
        h, c = make_inputs()
        for mode in ("full", "scale", "shift"):
            head = build(UnifiedHead, film_mode=mode, vae_mode="deterministic")
            out, mu, lv = head(h, c)
            # 手工复算：pooled -> mu -> 调制 -> from_latent -> recon
            B = h.shape[0] // NS
            pooled = h[:, :-2, :].mean(dim=1).reshape(B, NS, DM)
            mu_ref = head.to_mu(pooled.reshape(B, -1))
            self.assertTrue(torch.equal(mu, mu_ref))
            fr = head.film(c)
            if mode == "full":
                g, b = fr.chunk(2, dim=-1); z = mu_ref * (1 + g) + b
            elif mode == "scale":
                z = mu_ref * (1 + fr)
            else:
                z = mu_ref + fr
            ref = head.recon(head.from_latent(z).reshape(B, NS, DM))
            self.assertTrue(torch.allclose(out, ref, atol=0, rtol=0), mode)

    def test_no_film_identity_path(self):
        h, c = make_inputs()
        head = build(UnifiedHead, use_film=False, vae_mode="deterministic")
        out, mu, _ = head(h, c)
        B = h.shape[0] // NS
        ref = head.recon(head.from_latent(mu).reshape(B, NS, DM))
        self.assertTrue(torch.equal(out, ref))

    def test_seed_reproducibility(self):
        a = build(UnifiedHead, seed=123, film_mode="scale")
        b = build(UnifiedHead, seed=123, film_mode="scale")
        for k in a.state_dict():
            self.assertTrue(torch.equal(a.state_dict()[k], b.state_dict()[k]))


class TestStrictVAE(unittest.TestCase):
    def test_kl_weight_zero(self):
        self.assertEqual(effective_kl_weight("deterministic", 1e-3), 0.0)
        self.assertEqual(effective_kl_weight("sample_nokl", 1e-3), 0.0)
        self.assertEqual(effective_kl_weight("legacy", 1e-3), 1e-3)
        self.assertEqual(effective_kl_weight("full", 1e-3), 1e-3)

    def test_deterministic_no_sampling(self):
        head = build(UnifiedHead, vae_mode="deterministic")
        h, c = make_inputs()
        o1 = head(h, c); o2 = head(h, c)
        for a, b in zip(o1, o2):
            self.assertTrue(torch.equal(a, b), "deterministic 两次前向不一致（存在采样）")
        # z == mu：输出等于不调制不采样的手工重构（use_film=False）
        head2 = build(UnifiedHead, vae_mode="deterministic", use_film=False)
        out, mu, lv = head2(h, c)
        B = h.shape[0] // NS
        ref = head2.recon(head2.from_latent(mu).reshape(B, NS, DM))
        self.assertTrue(torch.equal(out, ref))
        # 后验参数保留（lv 非零返回，用于后验分析）
        self.assertGreater(lv.abs().sum().item(), 0.0)

    def test_sample_nokl_sampling_active(self):
        head = build(UnifiedHead, vae_mode="sample_nokl")
        h, c = make_inputs()
        torch.manual_seed(1); o1 = head(h, c)
        torch.manual_seed(2); o2 = head(h, c)
        self.assertFalse(torch.equal(o1[0], o2[0]), "sample_nokl 未采样")
        self.assertGreater(o1[2].abs().sum().item(), 0.0, "logvar 被置零")

    def test_deterministic_logvar_no_grad(self):
        head = build(UnifiedHead, vae_mode="deterministic")
        h, c = make_inputs()
        out, mu, lv = head(h, c)
        target = torch.zeros_like(out)
        r = nn.functional.l1_loss(out, target, reduction="none").sum(dim=(1, 2)).mean()
        w = effective_kl_weight("deterministic", 1e-3)
        loss = r + w * kl_divergence(mu, lv) if w > 0 else r
        loss.backward()
        self.assertIsNone(head.to_logvar.weight.grad,
                          "deterministic: KL/采样不应给 to_logvar 带来梯度")
        self.assertIsNotNone(head.to_mu.weight.grad)

    def test_legacy_novae_kl_is_mu_penalty_not_zero(self):
        # 历史口径记录：legacy noVAE 的 lv 置零后 KL=0.5*||mu||^2 ≠ 0（新严格臂消除此混杂）
        head = build(UnifiedHead, use_vae=False)
        h, c = make_inputs()
        _, mu, lv = head(h, c)
        self.assertTrue(torch.equal(lv, torch.zeros_like(lv)))
        kl = kl_divergence(mu, lv)
        expect = 0.5 * (mu ** 2).sum(dim=1).mean()
        self.assertTrue(torch.allclose(kl, expect))
        self.assertGreater(kl.item(), 0.0)


class TestInputNorm(unittest.TestCase):
    def test_perwindow_stats(self):
        rng = np.random.RandomState(0)
        xw = rng.randn(60, 14) * rng.uniform(0.5, 5, size=14) + rng.uniform(-10, 10, size=14)
        z = standardize_window(xw, "perwindow")
        self.assertTrue(np.allclose(z.mean(axis=0), 0, atol=1e-6))
        self.assertTrue(np.allclose(z.std(axis=0), 1, atol=1e-5))
        # 逐窗标准化不使用全局统计量
        z2 = standardize_window(xw, "perwindow", mx=np.full(14, 99.0), sx=np.full(14, 99.0))
        self.assertTrue(np.array_equal(z, z2))

    def test_global_uses_train_stats(self):
        rng = np.random.RandomState(1)
        xw = rng.randn(60, 14); mx = rng.randn(14); sx = rng.uniform(0.5, 2, 14)
        z = standardize_window(xw, "global", mx, sx)
        self.assertTrue(np.array_equal(z, (xw - mx) / sx))
        with self.assertRaises(ValueError):
            standardize_window(xw, "global")

    def test_identity_norm(self):
        m = IdentityNorm()
        x = torch.randn(4, 60)
        y, (loc, scale) = m(x)
        self.assertTrue(torch.equal(y, x))
        self.assertTrue(torch.equal(loc, torch.zeros(4, 1)))
        self.assertTrue(torch.equal(scale, torch.ones(4, 1)))
        self.assertTrue(torch.equal(m.inverse(y, (loc, scale)), x))


class TestHeadMeta(unittest.TestCase):
    def test_concat_interface(self):
        head = build(UnifiedHead, concat=True)
        self.assertEqual(head.to_mu.in_features, NS * DM + CDIM)

    def test_invalid_modes_rejected(self):
        with self.assertRaises(ValueError):
            build(UnifiedHead, film_mode="both")
        with self.assertRaises(ValueError):
            build(UnifiedHead, vae_mode="noKL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
