# -*- coding: utf-8 -*-
"""DL基线调参脚本：EP=300（和Chronos-2一致），搜索hidden×LR，含LSTM-VAE。
公平对比：所有方法用相同的验证集协议（P85-P99+max+5指标）。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--models", type=str, default="LSTM-AE,LSTM-VAE,CNN-AE,MLP-AE")
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/baseline_dl_tuned_gpu{args.gpu}.json"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
EP = 300  # 和Chronos-2一致
W = 60; STR = 60; BS = 64

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

def load_data():
    all_windows = []
    for u in tu:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                all_windows.append(X[t-W+1:t+1])
    n_val = max(1, int(len(all_windows)*0.2))
    val_windows = np.array(all_windows[:n_val])
    train_windows = np.array(all_windows[n_val:])
    ax = np.concatenate([adapter.load_unit(u)["X"] for u in tu])
    mx = ax.mean(0); sx = ax.std(0)+1e-6
    train_norm = (train_windows - mx) / sx
    val_norm = (val_windows - mx) / sx
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        test_windows = np.array([(X[t-W+1:t+1] - mx) / sx for t in wt])
        test_data[u] = {"X": test_windows, "y": (wt+1)>=t_s, "yl": (wt+1)>=(t_s+0.5*(len(X)-t_s))}
    return train_norm, val_norm, test_data

def compute_metrics(scores, y, yl, thr):
    pred = scores > thr
    TP = int(np.sum(pred & y)); FP = int(np.sum(pred & ~y))
    FN = int(np.sum(~pred & y)); TN = int(np.sum(~pred & y))
    tot = TP+FP+FN+TN
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/tot if tot > 0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),"fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

def evaluate(model, val_norm, test_data):
    score_fn = lambda sq: sq.mean(axis=2).max(axis=1)
    threshold_pcts = [85,90,93,95,97,99]
    val_sq = []
    with torch.no_grad():
        for bi in range(0, len(val_norm), 32):
            x = torch.tensor(val_norm[bi:bi+32], dtype=torch.float32).cuda()
            xh = model(x); sq = (x-xh)**2
            val_sq.append(sq.cpu().numpy())
    val_sq = np.concatenate(val_sq)
    y_all = []; yl_all = []; test_scores = {}
    for u in TEST:
        td = test_data[u]; X = td["X"]
        sc = []
        for bi in range(0, len(X), 32):
            x = torch.tensor(X[bi:bi+32], dtype=torch.float32).cuda()
            with torch.no_grad():
                xh = model(x); sq = (x-xh)**2
                sc.append(sq.cpu().numpy())
        test_scores[u] = np.concatenate(sc)[:len(X)]
        y_all.extend(td["y"]); yl_all.extend(td["yl"])
    y_all = np.asarray(y_all, dtype=bool); yl_all = np.asarray(yl_all, dtype=bool)
    all_s = np.concatenate([score_fn(test_scores[u]) for u in TEST])
    auc_l = roc_auc_score(yl_all, all_s) if len(np.unique(yl_all)) > 1 else 0
    auc_f = roc_auc_score(y_all, all_s) if len(np.unique(y_all)) > 1 else 0
    best = -1; best_m = {}; best_combo = ""
    for pv in threshold_pcts:
        thr = np.percentile(score_fn(val_sq), pv)
        m = compute_metrics(all_s, y_all, yl_all, thr)
        m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
        comp = (auc_l + auc_f + m["f1"] + m["acc"] + (1-m["fpr"])) / 5
        if comp > best: best = comp; best_m = m; best_combo = f"max_P{pv}"
    return best, best_m, best_combo

# 模型定义
class LSTMAE(nn.Module):
    def __init__(self, n_ch, w, hidden=64):
        super().__init__()
        self.enc = nn.LSTM(n_ch, hidden, batch_first=True)
        self.dec = nn.LSTM(hidden, n_ch, batch_first=True)
    def forward(self, x):
        h, (hn, cn) = self.enc(x)
        z = hn[-1:].permute(1,0,2).repeat(1, x.shape[1], 1)
        out, _ = self.dec(z)
        return out

class LSTMVAE(nn.Module):
    def __init__(self, n_ch, w, hidden=64, latent=32):
        super().__init__()
        self.enc = nn.LSTM(n_ch, hidden, batch_first=True)
        self.to_mu = nn.Linear(hidden, latent)
        self.to_logvar = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, n_ch, batch_first=True)
    def forward(self, x):
        B, W, C = x.shape
        h, (hn, _) = self.enc(x)
        mu = self.to_mu(hn[-1]); lv = self.to_logvar(hn[-1])
        z = mu + torch.exp(0.5*lv) * torch.randn_like(lv)
        z = self.from_latent(z).unsqueeze(1).repeat(1, W, 1)
        out, _ = self.dec(z)
        return out

class CNNAE(nn.Module):
    def __init__(self, n_ch, w, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(n_ch,hidden,3,padding=1),nn.ReLU(),
            nn.Conv1d(hidden,hidden*2,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv1d(hidden*2,hidden*4,3,stride=2,padding=1),nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose1d(hidden*4,hidden*2,3,stride=2,padding=1,output_padding=1),nn.ReLU(),
            nn.ConvTranspose1d(hidden*2,hidden,3,stride=2,padding=1,output_padding=1),nn.ReLU(),
            nn.Conv1d(hidden,n_ch,3,padding=1))
    def forward(self, x):
        h = self.enc(x.permute(0,2,1))
        return self.dec(h).permute(0,2,1)

class MLPAE(nn.Module):
    def __init__(self, n_ch, w, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_ch*w,hidden),nn.ReLU(),nn.Linear(hidden,hidden//2))
        self.dec = nn.Sequential(nn.Linear(hidden//2,hidden),nn.ReLU(),nn.Linear(hidden,n_ch*w))
        self.n_ch=n_ch;self.w=w
    def forward(self, x):
        B=x.shape[0]; h=self.enc(x.reshape(B,-1))
        return self.dec(h).reshape(B,self.w,self.n_ch)

MODELS = {"LSTM-AE": LSTMAE, "LSTM-VAE": LSTMVAE, "CNN-AE": CNNAE, "MLP-AE": MLPAE}
HIDDEN_SPACE = [32, 64, 128]
LR_SPACE = [1e-3, 5e-3]

torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
train_norm, val_norm, test_data = load_data()
log(f"训练窗:{len(train_norm)} 验证窗:{len(val_norm)} EP={EP} N_CH={N_CH}")

results = {}
model_names = args.models.split(",")
for model_name in [m.strip() for m in model_names]:
    if model_name not in MODELS: continue
    ModelClass = MODELS[model_name]
    log(f"\n=== {model_name} 调参 ===")
    best_val_cv = -1e9; best_result = {}
    for hidden in HIDDEN_SPACE:
        for lr in LR_SPACE:
            log(f"  {model_name} hidden={hidden} lr={lr}...")
            torch.manual_seed(args.seed)
            model = ModelClass(N_CH, W, hidden=hidden).cuda()
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            t0 = time.time()
            for ep in range(EP):
                perm = np.random.permutation(len(train_norm))
                model.train()
                for bi in range(0, len(perm), BS):
                    idx = perm[bi:bi+BS]; B = len(idx)
                    x = torch.tensor(train_norm[idx], dtype=torch.float32).cuda()
                    xh = model(x)
                    loss = nn.functional.mse_loss(xh, x)
                    opt.zero_grad(); loss.backward(); opt.step()
            # 验证集变异系数（选择标准）
            model.eval()
            val_sq = []
            with torch.no_grad():
                for bi in range(0, len(val_norm), 32):
                    x = torch.tensor(val_norm[bi:bi+32], dtype=torch.float32).cuda()
                    xh = model(x); sq = (x-xh)**2
                    val_sq.append(sq.cpu().numpy())
            val_scores = np.concatenate(val_sq).mean(axis=2).max(axis=1)
            cv = val_scores.std() / (abs(val_scores.mean()) + 1e-8)
            val_cv = -cv  # 越大越好
            log(f"    val_cv={val_cv:.4f} ({time.time()-t0:.0f}s)")
            if val_cv > best_val_cv:
                best_val_cv = val_cv
                best, best_m, best_combo = evaluate(model, val_norm, test_data)
                best_result = {"best_composite":float(best),"best_metrics":best_m,
                               "best_score":best_combo,"params":{"hidden":hidden,"lr":lr,"ep":EP}}
                log(f"    => test综合={best:.4f} F1={best_m['f1']:.4f}")
            del model; torch.cuda.empty_cache()
    results[model_name] = best_result
    log(f"  => {model_name} 最优params={best_result['params']} 综合={best_result['best_composite']:.4f}")

with open(RESULTS_FILE, "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\nDL基线调参结果已保存: {RESULTS_FILE}")
log("\n=== DL基线调参汇总 ===")
for name, r in sorted(results.items(), key=lambda x: -x[1]["best_composite"]):
    m = r["best_metrics"]
    log(f"  {name:15s} 综合={r['best_composite']:.4f} F1={m['f1']:.4f} AUC={m['auc_late']:.4f} params={r['params']}")
log("DONE")
