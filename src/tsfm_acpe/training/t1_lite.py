# -*- coding: utf-8 -*-
"""T1-lite 训练：健康窗 + 夸张斜坡课程 → pinball + 条件辅助损失。

训练对象：LoRA delta（+条件辅助头）。协变量模式 MetaRef 无新参数（ADR-0012）。
`forward_loss_fn(batch)->torch.Tensor` 由调用方绑定到真实 pipeline + pinball（服务器）；
本地以 fake 验证训练循环逻辑（test_m1.py::test_t1_train_step_mock）。
"""
import argparse
import os

import numpy as np

from .metaref import EPS, RATE_MULTIPLIERS, nu_vector, window_stats


def build_corpus(adapter, labels_df, cfg, n_windows_per_unit=2000, seed=0):
    """→ list of dict(X_ext (W,C+1) or (W,C), nu_now, nu_next, mult)。

    参考统计=前 3 周期；相邻窗对提供健康延续监督；斜坡增强=×{10,100,1000}。
    严格排除 test 机组（仅 train/calib）。
    """
    from .metaref import attach_meta
    rng = np.random.default_rng(seed)
    W = cfg["window"]["W"]
    stride = max(cfg["window"]["stride"], 30)
    from .metaref import RampAugmentor
    aug = RampAugmentor(base_rate_per_step=1e-4, seed=seed)
    corpus = []
    for u in adapter.units(which=("train", "calib")):
        try:
            ud = adapter.load_unit(u)
        except Exception:
            continue
        X, cyc = ud["X"], ud["cyc"]
        n_cyc = cfg["eval"]["far_baseline_cycles"]
        ref_rows = cyc < n_cyc
        if ref_rows.sum() < W:
            continue
        mu_ref, sd_ref = window_stats(X[ref_rows])
        sd_ref = np.where(sd_ref > EPS, sd_ref, EPS)
        wt = np.arange(W - 1, len(X) - 1, stride)[:n_windows_per_unit]
        for mult in (0.0,) + RATE_MULTIPLIERS:
            for i in range(len(wt) - 1):
                a, b = wt[i], wt[i + 1]
                Xa = X[a - W + 1:a + 1]
                Xb = X[b - W + 1:b + 1]
                if mult > 0:
                    Xa = aug.apply(Xa, mult)
                    Xb = aug.apply(Xb, mult)
                ma, mb = window_stats(Xa), window_stats(Xb)
                corpus.append(dict(
                    X_ext=attach_meta(Xa, mu_ref, sd_ref),
                    nu_now=nu_vector(ma[0], ma[1], mu_ref, sd_ref),
                    nu_next=nu_vector(mb[0], mb[1], mu_ref, sd_ref),
                    mult=mult))
    rng.shuffle(corpus)
    return corpus


def train(m1, corpus, *, forward_loss_fn, epochs=3, lr=1e-3, lam=0.5,
          val_fn=None, ckpt_dir="runs/ckpts", run_id="t1", batch_size=8, device="cuda"):
    """训练循环（mock-friendly）。

    forward_loss_fn(batch) → torch.Tensor（pinball，由调用方绑定 pipeline）。
    若 m1.aux_head 存在：每批附加 λ·Huber(head(REG_embed), nu_next)。
    返回 history=[{epoch, train_loss, val_metric}]；早停=val 连续两轮不改善。
    """
    import torch
    from .metaref import REG_INDEX

    params = []
    for w in getattr(m1, "_lora", []):
        params += [p for p in w.parameters() if p.requires_grad]
    if m1.aux_head is not None:
        params += list(m1.aux_head.parameters())
    if not params:
        return [{"epoch": 0, "train_loss": 0.0, "val_metric": val_fn(m1) if val_fn else None,
                 "note": "无可训参数（协变量模式无 LoRA/aux）"}]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    history = []
    best_val, best_state = None, None
    for ep in range(epochs):
        losses = []
        for i in range(0, len(corpus), batch_size):
            batch = corpus[i:i + batch_size]
            loss = forward_loss_fn(batch)
            if m1.aux_head is not None and hasattr(forward_loss_fn, "embed_fn"):
                embs = forward_loss_fn.embed_fn(batch)            # list[(n_var,patches+2,d)]
                regs = torch.stack([e[:, REG_INDEX, :].mean(0) for e in embs])
                nu_next = torch.tensor(np.stack([b["nu_next"] for b in batch]), dtype=torch.float32, device=regs.device)
                loss = loss + lam * m1.aux_head.loss(m1.aux_head(regs), nu_next)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        val = val_fn(m1) if val_fn else None
        history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_metric": val})
        if val is not None and (best_val is None or val > best_val):
            best_val = val
            best_state = {k: v.detach().clone() for k, v in enumerate(params)}
        elif val is not None and len(history) >= 2 and history[-2]["val_metric"] is not None \
                and val <= history[-2]["val_metric"]:
            break
    os.makedirs(ckpt_dir, exist_ok=True)
    if best_state is not None:
        for i, p in enumerate(params):
            p.data.copy_(best_state[i])
    if m1.aux_head is not None:
        import torch
        torch.save(m1.aux_head.state_dict(), os.path.join(ckpt_dir, f"{run_id}_aux.pt"))
    return history


def dry_run(n_channels=14, d_model=64, batch=8, steps=5, lam=0.5):
    """本地损失链验证（随机嵌入+ν）。"""
    import torch
    from .metaref import HealthContinuationHead
    head = HealthContinuationHead(d_model, n_channels)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        emb = torch.randn(batch, d_model, requires_grad=True)
        nu = torch.randn(batch, 2 * n_channels)
        pinball = torch.nn.functional.huber_loss(torch.randn(batch), torch.randn(batch))
        aux = head.loss(head(emb), nu)
        loss = pinball + lam * aux
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return dict(losses=losses, finite=all(np.isfinite(losses)),
                grad_ok=all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tsfm_acpe.training.t1_lite")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args(argv)
    if a.dry_run:
        r = dry_run(steps=3)
        print("T1-lite dry-run:", {k: (v if k != 'losses' else [round(x, 4) for x in v]) for k, v in r.items()})
        assert r["finite"] and r["grad_ok"]
        return
    raise SystemExit("正式训练需在有权重/GPU 环境执行：load M1Wrapper → build_corpus → train(forward_loss_fn=绑定 pipeline pinball)")


if __name__ == "__main__":
    main()
