# -*- coding: utf-8 -*-
"""T1-lite 训练骨架：健康窗 + 夸张斜坡课程 → pinball + 健康延续辅助损失。

训练对象：仅 MetaRef 扩展权重 + LoRA delta + 辅助头（骨干基座冻结）。
--dry-run：本地无权重验证损失链（随机嵌入）；正式训练在服务器（权重+GPU）执行。
语料纪律：仅 dev/calib 机组准健康段（排除 test）；斜坡增强=对健康窗调制（无真实故障标签）。
"""
import argparse

import numpy as np
import torch

from .metaref import (EPS, RATE_MULTIPLIERS, REG_INDEX, HealthContinuationHead,
                      RampAugmentor, nu_vector, window_stats)


def build_corpus(adapter, labels_df, cfg, n_windows_per_unit=2000, seed=0):
    """→ list of dict(X_ext (W,C+1), nu_now (2C,), nu_next (2C,), mult)。

    参考统计 μ_ref/σ_ref = 该机前 3 周期（近似零退化段，ADR-0001）；
    相邻窗对 (w_i, w_{i+1}) 提供健康延续监督 nu_next。
    斜坡增强窗：对 X 施加 ×{10,100,1000} 斜坡后重算 ν（meta 通道随调制移动=学习信号）。
    """
    rng = np.random.default_rng(seed)
    W = cfg["window"]["W"]
    stride = max(cfg["window"]["stride"], 30)
    aug = RampAugmentor(base_rate_per_step=1e-4, seed=seed)
    corpus = []
    for u in adapter.units(which=("train", "calib")):
        ud = adapter.load_unit(u)
        X, cyc = ud["X"], ud["cyc"]
        n_cyc = cfg["eval"]["far_baseline_cycles"]
        ref_rows = cyc < n_cyc
        if ref_rows.sum() < W:
            continue
        mu_ref, sd_ref = window_stats(X[ref_rows])
        sd_ref = np.where(sd_ref > EPS, sd_ref, EPS)
        wt = np.arange(W - 1, len(X) - 1, stride)[:n_windows_per_unit]
        for mult in (0.0,) + RATE_MULTIPLIERS:      # 0=原始健康窗
            for i in range(len(wt) - 1):
                a, b = wt[i], wt[i + 1]
                Xa = X[a - W + 1:a + 1]
                Xb = X[b - W + 1:b + 1]
                if mult > 0:
                    Xa = aug.apply(Xa, mult)
                    Xb = aug.apply(Xb, mult)
                from .metaref import attach_meta
                ma, mb = window_stats(Xa), window_stats(Xb)
                corpus.append(dict(
                    X_ext=attach_meta(Xa, mu_ref, sd_ref),
                    nu_now=nu_vector(ma[0], ma[1], mu_ref, sd_ref),
                    nu_next=nu_vector(mb[0], mb[1], mu_ref, sd_ref),
                    mult=mult))
    rng.shuffle(corpus)
    return corpus


def dry_run(n_channels=14, d_model=64, batch=8, steps=5, lam=0.5):
    """本地损失链验证：随机嵌入 + 随机 ν，确认 pinball/aux 组合可反传、有限。"""
    head = HealthContinuationHead(d_model, n_channels)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        emb = torch.randn(batch, d_model)
        nu = torch.randn(batch, 2 * n_channels)
        q = torch.randn(batch, 21)
        z = torch.randn(batch)
        pinball = torch.nn.functional.huber_loss(q.mean(-1), z, delta=1.0)  # 占位：真实 pinball 在服务器 forward 内计算
        aux = head.loss(head(emb), nu)
        loss = pinball + lam * aux
        opt.zero_grad()
        loss.backward()
        losses.append(float(loss.detach()))
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    return dict(losses=losses, finite=all(np.isfinite(losses)), grad_ok=grad_ok)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tsfm_acpe.training.t1_lite")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.dry_run:
        r = dry_run()
        print("T1-lite dry-run:", {k: (v if k != 'losses' else [round(x, 4) for x in v]) for k, v in r.items()})
        assert r["finite"] and r["grad_ok"]
        return
    # 服务器路径：加载 pipeline → expand_input_linears(3P→4P) → inject_lora → 辅助头
    # → build_corpus → 逐批 forward（pinball on 21 分位头 + λ·aux on REG 嵌入）→ 早停于 holdout 检测指标
    raise SystemExit("正式训练需在有权重/GPU 环境执行：见 scripts/provision_server.sh；"
                     "集成点=Chronos2Pipeline.model.input_patch_embedding 与 embed() 的 REG 嵌入（REG_INDEX 待探针核验）")


if __name__ == "__main__":
    main()
