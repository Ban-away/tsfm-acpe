# -*- coding: utf-8 -*-
"""
GPU2: noVAE版本 + 保存per-sensor sq
与GPU0(有VAE)对比：VAE如何影响per-sensor误差分布？
同时验证A+C改进在noVAE上是否更有效（如果VAE增加FPR，去掉VAE+A+C可能更优）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, random, argparse
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="2")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"
OUT_DIR = "/root/autodl-tmp/sq_analysis"

W=60; STR=60; EP=300; BS=64; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

# 关键区别：noVAE（确定性latent，无reparameterization，无KL）
class UnifiedHeadNoVAE(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu  # 确定性，无采样
        g, b = self.film(cond).chunk(2, dim=-1); z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

def load_data_split(W, STR, val_ratio=0.2):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        unit_windows=[]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
        n_val=max(1,int(len(unit_windows)*val_ratio))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
    aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
    train_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                    torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in train_windows_all]
    val_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                 torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in val_windows]
    test_data={}
    for u in TEST:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"wt":wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data

def compute_metrics(scores, y, yl, thr):
    pred = scores > thr
    TP=int(np.sum(pred&y));FP=int(np.sum(pred&~y))
    FN=int(np.sum(~pred&y));TN=int(np.sum(~pred&~y))
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;acc=(TP+TN)/(TP+FP+FN+TN)
    return {"f1":f1,"fpr":fpr,"acc":acc,"prec":prec,"rec":rec}

train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)} (noVAE)")

torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()

ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape

# noVAE Head
head = UnifiedHeadNoVAE(N_S_actual, D_M, W, LATENT, N_W, DROP).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h, conds)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            loss = r  # 无KL
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            opt.step()
    sch.step()
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

pipe.model.eval(); head.eval()
os.makedirs(OUT_DIR, exist_ok=True)

# 验证集
val_sq_list = []; val_conds_list = []; val_scores_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, _, _ = head(h, conds)
        sq = (ctxs - xh)**2
        val_sq_list.append(sq.mean(dim=2).cpu().numpy())
        val_conds_list.append(conds.cpu().numpy())
        val_scores_list.append(sq.mean(dim=2).max(dim=1)[0].cpu().numpy())
val_sq_sensor = np.concatenate(val_sq_list)
val_conds = np.concatenate(val_conds_list)
val_scores = np.concatenate(val_scores_list)

# 测试集
test_sq_list = []; test_conds_list = []; test_scores_list = []
test_y_list = []; test_yl_list = []; test_units_list = []
for u in TEST:
    td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]
    for bi in range(0, len(wt), 32):
        wb = wt[bi:bi+32]; B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sq = (ctxs - xh)**2
            test_sq_list.append(sq.mean(dim=2).cpu().numpy())
            test_conds_list.append(conds.cpu().numpy())
            test_scores_list.append(sq.mean(dim=2).max(dim=1)[0].cpu().numpy())
    test_y_list.extend(td["y"]); test_yl_list.extend(td["yl"])
    test_units_list.extend([u]*len(td["y"]))
test_sq_sensor = np.concatenate(test_sq_list)
test_conds = np.concatenate(test_conds_list)
test_scores = np.concatenate(test_scores_list)
test_y = np.asarray(test_y_list, dtype=bool)
test_yl = np.asarray(test_yl_list, dtype=bool)
test_units = np.asarray(test_units_list)

np.savez_compressed(f"{OUT_DIR}/novae_eval_data.npz",
    val_sq_sensor=val_sq_sensor, val_conds=val_conds, val_scores_max=val_scores,
    test_sq_sensor=test_sq_sensor, test_conds=test_conds, test_scores_max=test_scores,
    test_y=test_y, test_yl=test_yl, test_units=test_units,
    sensor_names=np.array(adapter.var_names()[0]))

# 基准
thr = np.percentile(val_scores, 99)
m = compute_metrics(test_scores, test_y, test_yl, thr)
auc_l = roc_auc_score(test_yl, test_scores)
auc_f = roc_auc_score(test_y, test_scores)
comp = (auc_l + auc_f + m["f1"] + m["acc"] + (1-m["fpr"]))/5

log(f"\n{'='*60}")
log(f"noVAE结果（per-sensor sq已保存）")
log(f"{'='*60}")
log(f"综合={comp:.4f} F1={m['f1']:.4f} FPR={m['fpr']:.4f} AUC_l={auc_l:.4f} AUC_f={auc_f:.4f}")

# A+C改进
# A1: 逆误差加权
weights_inv = 1.0/(val_sq_sensor.mean(axis=0)+1e-8); weights_inv /= weights_inv.sum()
score_a1 = (test_sq_sensor*weights_inv[np.newaxis,:]).sum(axis=1)
val_a1 = (val_sq_sensor*weights_inv[np.newaxis,:]).sum(axis=1)
thr_a1 = np.percentile(val_a1, 99)
m_a1 = compute_metrics(score_a1, test_y, test_yl, thr_a1)
comp_a1 = (roc_auc_score(test_yl,score_a1)+roc_auc_score(test_y,score_a1)+m_a1["f1"]+m_a1["acc"]+(1-m_a1["fpr"]))/5
log(f"A1(逆误差加权): 综合={comp_a1:.4f} F1={m_a1['f1']:.4f} FPR={m_a1['fpr']:.4f}")

# A3: 方差归一化
sstd = val_sq_sensor.std(axis=0)+1e-8
score_a3 = (test_sq_sensor/sstd[np.newaxis,:]).mean(axis=1)
val_a3 = (val_sq_sensor/sstd[np.newaxis,:]).mean(axis=1)
thr_a3 = np.percentile(val_a3, 99)
m_a3 = compute_metrics(score_a3, test_y, test_yl, thr_a3)
comp_a3 = (roc_auc_score(test_yl,score_a3)+roc_auc_score(test_y,score_a3)+m_a3["f1"]+m_a3["acc"]+(1-m_a3["fpr"]))/5
log(f"A3(方差归一化): 综合={comp_a3:.4f} F1={m_a3['f1']:.4f} FPR={m_a3['fpr']:.4f}")

# C1: 工况自适应阈值
all_conds = np.concatenate([val_conds, test_conds])
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10).fit(all_conds)
val_clusters = kmeans.predict(val_conds); test_clusters = kmeans.predict(test_conds)
pred_c1 = np.zeros(len(test_scores), dtype=bool)
for c in range(5):
    mask = val_clusters == c
    thr_c = np.percentile(val_scores[mask], 99) if mask.sum()>10 else np.percentile(val_scores, 99)
    pred_c1[test_clusters==c] = test_scores[test_clusters==c] > thr_c
TP=int(np.sum(pred_c1&test_y));FP=int(np.sum(pred_c1&~test_y))
FN=int(np.sum(~pred_c1&test_y));TN=int(np.sum(~pred_c1&~test_y))
f1_c1=2*TP/(2*TP+FP+FN) if 2*TP+FP+FN>0 else 0
fpr_c1=FP/(FP+TN) if FP+TN>0 else 0;acc_c1=(TP+TN)/(TP+FP+FN+TN)
comp_c1=(auc_l+auc_f+f1_c1+acc_c1+(1-fpr_c1))/5
log(f"C1(工况自适应): 综合={comp_c1:.4f} F1={f1_c1:.4f} FPR={fpr_c1:.4f}")

# C2: A3+C1组合
pred_c2 = np.zeros(len(score_a3), dtype=bool)
for c in range(5):
    vmask = val_clusters==c
    thr_c = np.percentile(val_a3[vmask], 99) if vmask.sum()>10 else np.percentile(val_a3, 99)
    pred_c2[test_clusters==c] = score_a3[test_clusters==c] > thr_c
TP2=int(np.sum(pred_c2&test_y));FP2=int(np.sum(pred_c2&~test_y))
FN2=int(np.sum(~pred_c2&test_y));TN2=int(np.sum(~pred_c2&~test_y))
f1_c2=2*TP2/(2*TP2+FP2+FN2) if 2*TP2+FP2+FN2>0 else 0
fpr_c2=FP2/(FP2+TN2) if FP2+TN2>0 else 0;acc_c2=(TP2+TN2)/(TP2+FP2+FN2+TN2)
comp_c2=(roc_auc_score(test_yl,score_a3)+roc_auc_score(test_y,score_a3)+f1_c2+acc_c2+(1-fpr_c2))/5
log(f"C2(A3+C1组合): 综合={comp_c2:.4f} F1={f1_c2:.4f} FPR={fpr_c2:.4f}")

log(f"\n对比: noVAE基准={comp:.4f} vs VAE基准(C0)=0.901")
log(f"noVAE+A+C最优: {max(comp_a1, comp_a3, comp_c1, comp_c2):.4f}")
log(f"\nDONE")
