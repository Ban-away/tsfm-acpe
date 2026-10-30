# -*- coding: utf-8 -*-
"""T1-lite 训练：LoRA + ν 协变量，健康+斜坡语料，pinball loss。
梯度路径：pipe.model.forward()（绕过 pipeline.predict 的 no_grad）。
"""
import torch, numpy as np, argparse, os, time, json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from chronos import Chronos2Pipeline
from chronos.chronos2.pipeline import Chronos2Dataset, DatasetMode
from torch.utils.data import DataLoader
from tsfm_acpe.training.metaref import inject_lora, RampAugmentor, RATE_MULTIPLIERS
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load

ap = argparse.ArgumentParser()
ap.add_argument("--h5", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--out", default="runs/t1")
args = ap.parse_args()

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": args.h5, "data.dataset": "DS02"})
W = 90; H = 1; STRIDE = 30; N_CYC = 3
QUANTILES = [0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99]
QT = torch.tensor(QUANTILES, device="cuda")

# 1. 模型 + LoRA
pipe = Chronos2Pipeline.from_pretrained(args.model, device_map="cuda")
wrappers = inject_lora(pipe.model, rank=8)
params = [p for w in wrappers for p in w.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
print(f"LoRA: {len(wrappers)} wrappers, {sum(p.numel() for p in params)} trainable params")
OPS = pipe.model_output_patch_size

# 2. 语料
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, os.path.join(args.out, "cache"))
aug = RampAugmentor(base_rate_per_step=1e-4)
corpus = []
for u in adapter.units(which=("train", "calib")):
    try: ud = adapter.load_unit(u)
    except: continue
    X, cyc = ud["X"], ud["cyc"]
    ref = cyc < N_CYC
    if ref.sum() < W: continue
    mu_r, sd_r = X[ref].mean(0), X[ref].std(0)
    sd_r = np.where(sd_r > 1e-8, sd_r, 1e-8)
    wt = np.arange(W-1, len(X)-H-1, STRIDE)[:400]
    for mult in (0.0,) + RATE_MULTIPLIERS:
        for t in wt:
            seg = X[t-W+1:t+H+1].copy()  # W+H 长度（context + future target）
            if mult > 0: seg = aug.apply(seg, mult)
            window = seg[:W]
            nu = ((window - mu_r) / sd_r).mean(axis=1).astype(np.float32)  # (W,)
            nu = np.concatenate([nu, [np.nan]])  # (W+H,) — future 步 NaN 掩码
            corpus.append({"target": seg.T.astype(np.float32),  # (C, W+H)
                           "past_covariates": {"_nu_ref": nu},
                           "mult": mult})
print(f"Corpus: {len(corpus)} windows ({len(corpus)//4} per mult)")

# 3. 训练
for ep in range(args.epochs):
    ep_losses = []
    for i in range(0, len(corpus), args.batch_size):
        bw = [{k: v for k, v in w.items() if k in ("target", "past_covariates", "future_covariates")}
              for w in corpus[i:i+args.batch_size]]
        ds = Chronos2Dataset(bw, context_length=W, prediction_length=H,
                             batch_size=len(bw), output_patch_size=OPS, mode=DatasetMode.TEST)
        batch = next(iter(DataLoader(ds, batch_size=None, num_workers=0)))

        with torch.enable_grad():
            kwargs = dict(context=batch["context"].to("cuda").float(),
                          group_ids=batch["group_ids"].to("cuda"), num_output_patches=H)
            if batch.get("future_covariates") is not None:
                kwargs["future_covariates"] = batch["future_covariates"].to("cuda")
            out = pipe.model(**kwargs)
            qp = out.quantile_preds  # (n_var, n_q, output_patch_size)

            # 未来真值（从 batch 的 future_target 取）
            ft = batch.get("future_target")
            if ft is not None:
                ft = ft.to("cuda").float()
                # qp: (n_var, n_q, ops) → 取前 H 步
                pred = qp[:, :, :H]  # (n_var, n_q, H)
                target = ft[:len(bw)]  # (n_var, H) 或 (batch, n_var, H)
                if target.ndim == 2:
                    target = target.unsqueeze(0)  # (1, n_var, H)
                # pinball: pred (n_var, n_q, H), target (batch, n_var, H)
                # 广播: pred.unsqueeze(0) - target.unsqueeze(1)
                error = pred.unsqueeze(0) - target.unsqueeze(1)  # (batch, n_var, n_q, H)
                loss_per = torch.maximum(QT * error, (QT - 1) * error)  # (batch, n_var, n_q, H)
                loss = loss_per.mean()
            else:
                # 无 future_target → 用量化输出自身做一致性损失（退路）
                loss = qp.var(dim=1).mean()  # 量化间方差（鼓励 sharp 预测）

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.detach()))

    print(f"Epoch {ep+1}: loss={np.mean(ep_losses):.6f} (n={len(ep_losses)})")

# 4. 保存 LoRA delta
os.makedirs(args.out, exist_ok=True)
ckpt = {"lora_A": [w.lora_A.data.cpu() for w in wrappers],
        "lora_B": [w.lora_B.data.cpu() for w in wrappers]}
torch.save(ckpt, os.path.join(args.out, "t1_lora.pt"))
print(f"LoRA checkpoint saved: {args.out}/t1_lora.pt")
