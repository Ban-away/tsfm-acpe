# -*- coding: utf-8 -*-
"""重构检测头探针（3090 GPU 版）。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, "/root/autodl-tmp/code/src")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3
CALIB_UNITS = [16, 18]; TEST_UNITS = [11, 14, 15, 20]

print("=== 加载 Chronos-2 ===")
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, cov_names = adapter.var_names()
N_CH = len(tgt_names); D_MODEL = 768
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
print(f"  {N_CH} 通道 + {len(cov_names)} 工况")

def extract_features(u, max_win=500):
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)[:max_win]
    hidden_list, input_list, cond_list, rows_list = [], [], [], []
    BS = 32
    for i in range(0, len(wt), BS):
        wb = wt[i:i+BS]
        inputs = [{"target": X[t-W+1:t+1].T.astype(np.float32), "past_covariates": {}} for t in wb]
        embeds, _ = pipe.embed(inputs, batch_size=BS)
        for j, emb in enumerate(embeds):
            h = emb[:, :-2, :].mean(dim=1).cpu().numpy()  # (n_variates, d_model)
            hidden_list.append(h)
            input_list.append(X[wb[j]-W+1:wb[j]+1])
            cond_list.append(Wm[wb[j]-W+1:wb[j]+1].mean(axis=0))  # 窗内工况均值 (n_w,)
            rows_list.append(wb[j]+1)
    return np.array(hidden_list), np.array(input_list), np.array(cond_list), np.array(rows_list), ud

# 1. 提取特征
print("\n=== 1. 提取编码器特征 ===")
train_h, train_x, train_c = [], [], []
for u in CALIB_UNITS:
    print(f"  u{u}...", flush=True)
    h, x, c, rows, ud = extract_features(u, 400)
    cyc = ud["cyc"]; healthy = cyc[rows.astype(int)] < N_CYC
    train_h.append(h[healthy]); train_x.append(x[healthy]); train_c.append(c[healthy])
    print(f"    健康 {healthy.sum()}/{len(h)}")
train_h = np.concatenate(train_h); train_x = np.concatenate(train_x); train_c = np.concatenate(train_c)
print(f"  训练集: {train_h.shape[0]} 窗")

test_data = {}
for u in TEST_UNITS:
    print(f"  u{u}...", flush=True)
    h, x, c, rows, ud = extract_features(u, 10000)
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    y = rows >= t_s; y_l = rows >= (t_s + 0.5*(len(ud["X"])-t_s))
    test_data[u] = {"h": h, "x": x, "c": c, "y": y, "y_late": y_l}
    print(f"    {len(h)} 窗, pos={int(y.sum())}")

# 2. 训练 decoder
print("\n=== 2. 训练重构解码器 ===")
class ReconDecoder(nn.Module):
    def __init__(self, n_ch, d_model, win, cond_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_ch*d_model+cond_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_ch*win))
        self.n_ch, self.win = n_ch, win
    def forward(self, h, cond):
        h_flat = h.reshape(h.shape[0], -1)
        if cond.ndim == 1:
            cond = cond.reshape(h_flat.shape[0], -1)
        x = torch.cat([h_flat, cond], dim=1)
        return self.net(x).reshape(-1, self.win, self.n_ch)

decoder = ReconDecoder(N_CH, D_MODEL, W, len(cov_names)).cuda()
opt = torch.optim.AdamW(decoder.parameters(), lr=1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
tr_h = torch.tensor(train_h, dtype=torch.float32).cuda()
tr_x = torch.tensor(train_x, dtype=torch.float32).cuda()
tr_c = torch.tensor(train_c, dtype=torch.float32).cuda()
print(f"  shapes: h={tr_h.shape} x={tr_x.shape} c={tr_c.shape}")
BS = 32
for ep in range(100):
    perm = torch.randperm(len(train_h)); loss_sum = 0
    for i in range(0, len(train_h), BS):
        idx = perm[i:i+BS]
        x_hat = decoder(tr_h[idx], tr_c[idx])
        loss = nn.functional.mse_loss(x_hat, tr_x[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += loss.item()*len(idx)
    sched.step()
    if (ep+1)%20==0: print(f"  Ep {ep+1}: loss={loss_sum/len(train_h):.6f}")

# 3. 评测
print(f"\n=== 3. 评测 ===\n")
print(f"{'机组':<8} {'重构AUC全':<12} {'重构AUC后':<12} {'ν参考':<8} {'z\'参考':<8}")
print("-"*52)
print(f"{'(基线)':<16} {'':<12} {'':<12} {'0.65':<8} {'0.47':<8}")
print("-"*52)
results = {}; auc_list = []
for u, d in test_data.items():
    h = torch.tensor(d["h"], dtype=torch.float32).cuda()
    x = torch.tensor(d["x"], dtype=torch.float32).cuda()
    c = torch.tensor(d["c"], dtype=torch.float32).cuda()
    with torch.no_grad():
        x_hat = decoder(h, c)
        error = ((x-x_hat)**2).mean(dim=(1,2)).cpu().numpy()
    af = roc_auc_score(d["y"], error) if len(np.unique(d["y"]))>1 else float("nan")
    al = roc_auc_score(d["y_late"], error) if len(np.unique(d["y_late"]))>1 else float("nan")
    results[u] = {"auc_full": af, "auc_late": al, "n": len(d["y"])}
    print(f"  u{u:<6} {af:<12.4f} {al:<12.4f}")
    if not np.isnan(al): auc_list.append(al)
m = np.mean(auc_list) if auc_list else 0
print("-"*52)
print(f"  均值    {'':<12} {m:<12.4f}")
print(f"\n  重构 AUC: {m:.4f} | ν: 0.65 | z': 0.47")
if m > 0.65: print("  ✅ 重构 > ν → 模型改进有效且超越非参基线")
elif m > 0.55: print("  ⚠️ 有信号 → 需调优")
elif m > 0.52: print("  ⚠️ 微弱信号")
else: print("  ❌ 仍盲")
out = "/root/autodl-tmp/code/runs/recon_results.json"
with open(out, "w") as f: json.dump({"results": results, "mean": float(m)}, f, indent=2)
print(f"\n结果: {out}")
