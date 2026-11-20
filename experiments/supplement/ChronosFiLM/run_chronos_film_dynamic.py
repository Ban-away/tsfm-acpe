import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, "/root/autodl-tmp/code/experiments/supplement/UCI_MGT_EE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from run_relation_injection import apply_injection

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["uci", "independent"], required=True)
parser.add_argument("--arm", choices=["film", "nofilm"], required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--stride", type=int, default=5)
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
DEVICE = "cuda"
W = 60
BETA = 0.001
BATCH = 64
OUT = Path(os.getenv("CHRONOS_OUT", "/root/autodl-tmp/logs_results/ChronosFiLM_dynamic"))
OUT.mkdir(parents=True, exist_ok=True)
TAG = f"{args.dataset}_{args.arm}_s{args.seed}"


def log(message):
    print(f"[{TAG}] {message}", flush=True)


def load_uci():
    root = Path("/root/autodl-tmp/data/UCI_MGT_EE")
    frames = []
    for split, ids in [("train", [1, 9, 20, 21, 23, 24]), ("test", [4, 22])]:
        for ex in ids:
            df = pd.read_csv(root / split / f"ex_{ex}.csv")
            frames.append((split, ex, df))
    return frames


def load_independent():
    root = Path("/root/autodl-tmp/data/Independent_GasTurbine/Revised_Data_Turbine.xlsx")
    df = pd.read_excel(root, sheet_name="Filtered")
    df = df[(df["Gas fuel flow"] > 0) & (df["Real power"] > 0)].reset_index(drop=True)
    n = len(df)
    return [
        ("train", 1, df.iloc[:int(0.70 * n)].reset_index(drop=True)),
        ("val", 2, df.iloc[int(0.70 * n):int(0.85 * n)].reset_index(drop=True)),
        ("test", 3, df.iloc[int(0.85 * n):].reset_index(drop=True)),
    ]


if args.dataset == "uci":
    raw = load_uci()
    target_name = "el_power"
    driver_names = ["input_voltage"]
else:
    raw = load_independent()
    target_name = "Real power"
    driver_names = ["Compressor inlet air temp. (T1)", "Gas fuel flow", "Gas fuel pressure 1", "Frequency"]

train_frames = [x for x in raw if x[0] == "train"]
test_frames = [x for x in raw if x[0] == "test"]
train_target = np.concatenate([x[2][target_name].to_numpy(dtype=float) for x in train_frames])
train_drivers = np.concatenate([x[2][driver_names].to_numpy(dtype=float) for x in train_frames])
y_mean, y_std = train_target.mean(), train_target.std() + 1e-6
d_mean, d_std = train_drivers.mean(axis=0), train_drivers.std(axis=0) + 1e-6


def prepare(df):
    y = df[target_name].to_numpy(dtype=float)
    d = df[driver_names].to_numpy(dtype=float)
    return (y - y_mean) / y_std, (d - d_mean) / d_std


def windows(df):
    y, d = prepare(df)
    contexts, conditions, targets = [], [], []
    for t in range(W, len(df)):
        contexts.append(torch.tensor(y[t - W:t], dtype=torch.float32))
        conditions.append(torch.tensor(d[t], dtype=torch.float32))
        targets.append(float(y[t]))
    return contexts, conditions, targets


train_windows = []
for _, _, df in train_frames:
    train_windows.extend(zip(*windows(df)))
log(f"train_windows={len(train_windows)}")

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm


class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        shape = x.shape
        return x, (
            torch.zeros(*shape[:-1], 1, device=x.device, dtype=x.dtype),
            torch.ones(*shape[:-1], 1, device=x.device, dtype=x.dtype),
        )

    def inverse(self, x, loc_scale):
        return x


log("loading Chronos-2")
pipe = Chronos2Pipeline.from_pretrained("/root/autodl-tmp/models/amazon/chronos-2", device_map=DEVICE)
for name, module in list(pipe.model.named_modules()):
    if isinstance(module, InstanceNorm):
        parts = name.split(".")
        parent = pipe.model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], IdentityNorm())

with torch.no_grad():
    sample = train_windows[0][0].unsqueeze(0).to(DEVICE)
    hidden = pipe.model.encode(context=sample, group_ids=torch.zeros(1, dtype=torch.long, device=DEVICE))[0].last_hidden_state
D_M = hidden.shape[-1]
del hidden
torch.cuda.empty_cache()
log(f"D_M={D_M}")


class ResponseHead(nn.Module):
    def __init__(self, dim, cond_dim, use_film):
        super().__init__()
        self.to_mu = nn.Linear(dim, 64)
        self.to_lv = nn.Linear(dim, 64)
        self.use_film = use_film
        if use_film:
            self.film = nn.Linear(cond_dim, 128)
        self.from_latent = nn.Linear(64, dim)
        self.output = nn.Linear(dim, 1)

    def forward(self, hidden, cond):
        pooled = hidden[:, :-2, :].mean(dim=1)
        mu = self.to_mu(pooled)
        lv = self.to_lv(pooled)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv) if self.training else mu
        if self.use_film:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + gamma) + beta
        return self.output(self.from_latent(z)).squeeze(-1), mu, lv


head = ResponseHead(D_M, len(driver_names), args.arm == "film").to(DEVICE)
optimizer = torch.optim.AdamW([
    {"params": pipe.model.parameters(), "lr": 1e-4},
    {"params": head.parameters(), "lr": 5e-4},
], weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

start = time.time()
for epoch in range(args.epochs):
    pipe.model.train()
    head.train()
    permutation = np.random.permutation(len(train_windows))
    total_loss = 0.0
    for begin in range(0, len(permutation), BATCH):
        indices = permutation[begin:begin + BATCH]
        contexts = torch.stack([train_windows[i][0] for i in indices]).to(DEVICE)
        conditions = torch.stack([train_windows[i][1] for i in indices]).to(DEVICE)
        targets = torch.tensor([train_windows[i][2] for i in indices], dtype=torch.float32, device=DEVICE)
        hidden = pipe.model.encode(context=contexts, group_ids=torch.zeros(len(indices), dtype=torch.long, device=DEVICE))[0].last_hidden_state
        predictions, mu, lv = head(hidden, conditions)
        mse = nn.functional.mse_loss(predictions, targets)
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).mean()
        loss = mse + BETA * kl
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(pipe.model.parameters()) + list(head.parameters()), 1.0)
        optimizer.step()
        total_loss += float(loss.item())
    scheduler.step()
    if (epoch + 1) % 5 == 0:
        log(f"epoch={epoch + 1}/{args.epochs} loss={total_loss / max(1, len(permutation) // BATCH):.6f} elapsed={time.time() - start:.0f}s")


checkpoint = OUT / f"{TAG}_model.pt"
torch.save({"model": pipe.model.state_dict(), "head": head.state_dict()}, checkpoint)
log(f"checkpoint={checkpoint}")


def predict_free(df, anchor):
    y, d = prepare(df)
    forecast = y.copy()
    with torch.no_grad():
        for t in range(anchor, len(df), args.stride):
            context = torch.tensor(forecast[t - W:t], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            condition = torch.tensor(d[t], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            hidden = pipe.model.encode(context=context, group_ids=torch.zeros(1, dtype=torch.long, device=DEVICE))[0].last_hidden_state
            prediction, _, _ = head(hidden, condition)
            forecast[t] = float(prediction.item())
    known = np.arange(0, anchor, args.stride).tolist() + list(range(anchor, len(df), args.stride))
    if known[-1] != len(df) - 1:
        known.append(len(df) - 1)
        forecast[-1] = forecast[known[-2]]
    forecast = np.interp(np.arange(len(df)), np.asarray(known), forecast[known])
    return forecast * y_std + y_mean


def evaluate():
    pipe.model.eval()
    head.eval()
    records = []
    for _, experiment, df in test_frames:
        anchor = max(W, int(0.6 * len(df)))
        clean = predict_free(df, anchor)
        clean_actual = df[target_name].to_numpy(dtype=float)
        clean_scores = np.abs(clean_actual - clean)
        back = max(W, int(0.2 * len(df)))
        calib_end = max(back + 60, int(0.4 * len(df)))
        calib_forecast = predict_free(df, back)
        residual = np.abs(clean_actual[back:calib_end] - calib_forecast[back:calib_end])
        sigma = max(1.4826 * np.median(residual), 1e-6)
        theta = float(np.quantile(residual / sigma, 0.99))
        for kind in ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]:
            if args.dataset == "uci":
                injected = apply_injection(df, kind, anchor)
            else:
                injected = df.copy()
                scale = max(float(clean_actual[:anchor].std()), 1e-6)
                if kind == "gain_up":
                    injected.loc[anchor:, target_name] = df[target_name].iloc[anchor:] + 0.2 * (df[target_name].iloc[anchor:] - clean_actual[:anchor].mean())
                elif kind == "gain_down":
                    injected.loc[anchor:, target_name] = df[target_name].iloc[anchor:] - 0.2 * (df[target_name].iloc[anchor:] - clean_actual[:anchor].mean())
                elif kind == "delay_plus":
                    for col in driver_names:
                        injected.loc[anchor:, col] = df[col].shift(3).iloc[anchor:].bfill()
                elif kind in ["no_response", "stuck"]:
                    injected.loc[anchor:, target_name] = df[target_name].iloc[anchor - 1]
                elif kind == "bias":
                    injected.loc[anchor:, target_name] = df[target_name].iloc[anchor:] + 1.5 * scale
                elif kind == "drift":
                    injected.loc[anchor:, target_name] = df[target_name].iloc[anchor:] + scale * np.linspace(0, 1, len(df) - anchor)
            forecast = predict_free(injected, anchor)
            observed = injected[target_name].to_numpy(dtype=float)
            scores = np.abs(observed - forecast) / sigma
            clean_norm = clean_scores / sigma
            labels = np.zeros(len(scores), dtype=int) if kind == "clean" else (np.arange(len(scores)) >= anchor).astype(int)
            eval_scores = np.r_[scores, clean_norm]
            eval_labels = np.r_[labels, np.zeros(len(clean_norm), dtype=int)]
            mask = np.ones(len(eval_scores), dtype=bool)
            mask[:anchor + 60] = False
            records.append({
                "experiment": int(experiment), "kind": kind,
                "auc": roc_auc_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None,
                "pr_auc": average_precision_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None,
                "fpr": float(np.mean(clean_norm[anchor + 60:] > theta)) if kind == "clean" else None,
                "recall": float(np.mean(scores[anchor + 60:] > theta)) if kind != "clean" else None,
            })
    return records


records = evaluate()
frame = pd.DataFrame(records)
frame.to_csv(OUT / f"{TAG}_metrics.csv", index=False)
summary = frame.groupby("kind").agg(
    auc=("auc", "mean"), pr_auc=("pr_auc", "mean"), fpr=("fpr", "max"), recall=("recall", "mean")
).reset_index()
summary.to_csv(OUT / f"{TAG}_summary.csv", index=False)
verdict = {
    "dataset": args.dataset,
    "arm": args.arm,
    "seed": args.seed,
    "epochs": args.epochs,
    "stride": args.stride,
    "target": target_name,
    "drivers": driver_names,
    "auc_median": float(frame.auc.median()),
    "pr_auc_median": float(frame.pr_auc.median()),
    "fpr_max": float(frame.fpr.max()),
    "recall_median": float(frame.recall.median()),
    "protocol": "Full encoder fine-tuning + variational response head + optional FiLM, anchored free-run, per-sequence local calibration",
}
(OUT / f"{TAG}_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
log(json.dumps(verdict, ensure_ascii=False))
log("DONE")
