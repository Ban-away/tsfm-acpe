# -*- coding: utf-8 -*-
"""
训练C0 + 评测时保存per-sensor sq和per-window conditions
用于改进A(注意力加权score)和改进C(工况自适应阈值)的验证

保存数据：
- test_sq_sensor: (n_test, 14) 每传感器平均重构误差
- test_conditions: (n_test, 4) 工况
- test_labels: (n_test,) 标签y
- test_labels_late: (n_test,) 标签yl
- test_scores_max: (n_test,) 当前max score（基准）
- val_sq_sensor: (n_val, 14) 验证集per-sensor
- val_conditions: (n_val, 4) 验证集工况
- val_scores_max: (n_val,) 验证集max score
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/code/runs/full_validation"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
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

class UnifiedHead(nn.Module):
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
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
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

# 加载数据
train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")
N_S = N_CH

# 种子+模型加载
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
log(f"encode成功: N_S={N_S_actual}, D_M={D_M}")

head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# 训练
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
            kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
            loss = r + BETA*kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            opt.step()
    sch.step()
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测 + 保存per-sensor数据
pipe.model.eval(); head.eval()
os.makedirs(OUT_DIR, exist_ok=True)
log("开始评测+保存per-sensor数据...")

# 验证集
val_sq_sensor_list = []; val_conds_list = []; val_scores_max_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, _, _ = head(h, conds)
        sq = (ctxs - xh)**2  # (B, N_S, W)
        sq_sensor = sq.mean(dim=2).cpu().numpy()  # (B, N_S) per-sensor mean error
        scores_max = sq.mean(dim=2).max(dim=1)[0].cpu().numpy()  # (B,) max score
        val_sq_sensor_list.append(sq_sensor)
        val_conds_list.append(conds.cpu().numpy())
        val_scores_max_list.append(scores_max)

val_sq_sensor = np.concatenate(val_sq_sensor_list)  # (n_val, 14)
val_conds = np.concatenate(val_conds_list)  # (n_val, 4)
val_scores_max = np.concatenate(val_scores_max_list)  # (n_val,)

# 测试集
test_sq_sensor_list = []; test_conds_list = []; test_scores_max_list = []
test_y_list = []; test_yl_list = []; test_unit_list = []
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
            sq_sensor = sq.mean(dim=2).cpu().numpy()
            scores_max = sq.mean(dim=2).max(dim=1)[0].cpu().numpy()
            test_sq_sensor_list.append(sq_sensor)
            test_conds_list.append(conds.cpu().numpy())
            test_scores_max_list.append(scores_max)
    test_y_list.extend(td["y"])
    test_yl_list.extend(td["yl"])
    test_unit_list.extend([u]*len(td["y"]))

test_sq_sensor = np.concatenate(test_sq_sensor_list)  # (n_test, 14)
test_conds = np.concatenate(test_conds_list)  # (n_test, 4)
test_scores_max = np.concatenate(test_scores_max_list)  # (n_test,)
test_y = np.asarray(test_y_list, dtype=bool)
test_yl = np.asarray(test_yl_list, dtype=bool)
test_units = np.asarray(test_unit_list)

log(f"验证集: sq_sensor{val_sq_sensor.shape} conds{val_conds.shape} scores{val_scores_max.shape}")
log(f"测试集: sq_sensor{test_sq_sensor.shape} conds{test_conds.shape} scores{test_scores_max.shape}")
log(f"标签: y{test_y.shape} yl{test_yl.shape} units{test_units.shape}")

# 保存
np.savez_compressed(f"{OUT_DIR}/sq_analysis_data.npz",
    val_sq_sensor=val_sq_sensor, val_conds=val_conds, val_scores_max=val_scores_max,
    test_sq_sensor=test_sq_sensor, test_conds=test_conds, test_scores_max=test_scores_max,
    test_y=test_y, test_yl=test_yl, test_units=test_units,
    sensor_names=np.array(adapter.var_names()[0]),
    cond_names=np.array(["alt","Mach","TRA","T2"]))

log(f"数据已保存: {OUT_DIR}/sq_analysis_data.npz")
log(f"文件大小: {os.path.getsize(f'{OUT_DIR}/sq_analysis_data.npz')//1024}KB")

# 基准指标（当前max score）
from scipy import stats as sp_stats
def compute_metrics(scores, y, yl, thr):
    pred = scores > thr
    TP = int(np.sum(pred & y)); FP = int(np.sum(pred & ~y))
    FN = int(np.sum(~pred & y)); TN = int(np.sum(~pred & ~y))
    prec = TP/(TP+FP) if TP+FP>0 else 0; rec = TP/(TP+FN) if TP+FN>0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr = FP/(FP+TN) if FP+TN>0 else 0
    acc = (TP+TN)/(TP+FP+FN+TN)
    return {"f1":f1, "fpr":fpr, "acc":acc, "prec":prec, "rec":rec, "TP":TP, "FP":FP, "FN":FN, "TN":TN}

# 基准：P99阈值
thr_base = np.percentile(val_scores_max, 99)
m_base = compute_metrics(test_scores_max, test_y, test_yl, thr_base)
auc_l = roc_auc_score(test_yl, test_scores_max)
auc_f = roc_auc_score(test_y, test_scores_max)
comp_base = (auc_l + auc_f + m_base["f1"] + m_base["acc"] + (1-m_base["fpr"]))/5
log(f"\n基准(max_P99): 综合={comp_base:.4f} F1={m_base['f1']:.4f} FPR={m_base['fpr']:.4f} AUC_l={auc_l:.4f}")

# ========== 改进A：注意力加权score ==========
log("\n=== 改进A：注意力加权score ===")

# A1: 逆误差加权（误差小的传感器权重大，降噪传感器）
sensor_mean_val = val_sq_sensor.mean(axis=0)  # 各传感器验证集平均误差
weights_inv = 1.0 / (sensor_mean_val + 1e-8)
weights_inv = weights_inv / weights_inv.sum()
score_a1 = (test_sq_sensor * weights_inv[np.newaxis, :]).sum(axis=1)
val_score_a1 = (val_sq_sensor * weights_inv[np.newaxis, :]).sum(axis=1)
thr_a1 = np.percentile(val_score_a1, 99)
m_a1 = compute_metrics(score_a1, test_y, test_yl, thr_a1)
auc_l_a1 = roc_auc_score(test_yl, score_a1)
comp_a1 = (auc_l_a1 + roc_auc_score(test_y, score_a1) + m_a1["f1"] + m_a1["acc"] + (1-m_a1["fpr"]))/5
log(f"A1(逆误差加权): 综合={comp_a1:.4f} F1={m_a1['f1']:.4f} FPR={m_a1['fpr']:.4f} AUC_l={auc_l_a1:.4f}")

# A2: top-k传感器（只保留误差最大的k个传感器）
for k in [3, 5, 7]:
    topk_idx = np.argsort(sensor_mean_val)[-k:]  # 误差最大的k个传感器
    score_ak = test_sq_sensor[:, topk_idx].mean(axis=1)
    val_score_ak = val_sq_sensor[:, topk_idx].mean(axis=1)
    thr_ak = np.percentile(val_score_ak, 99)
    m_ak = compute_metrics(score_ak, test_y, test_yl, thr_ak)
    auc_l_ak = roc_auc_score(test_yl, score_ak)
    comp_ak = (auc_l_ak + roc_auc_score(test_y, score_ak) + m_ak["f1"] + m_ak["acc"] + (1-m_ak["fpr"]))/5
    log(f"A2(top{k}): 综合={comp_ak:.4f} F1={m_ak['f1']:.4f} FPR={m_ak['fpr']:.4f} AUC_l={auc_l_ak:.4f} 传感器={topk_idx}")

# A3: 方差归一化加权（误差/方差，类似z-score）
sensor_std_val = val_sq_sensor.std(axis=0) + 1e-8
score_a3 = (test_sq_sensor / sensor_std_val[np.newaxis, :]).mean(axis=1)
val_score_a3 = (val_sq_sensor / sensor_std_val[np.newaxis, :]).mean(axis=1)
thr_a3 = np.percentile(val_score_a3, 99)
m_a3 = compute_metrics(score_a3, test_y, test_yl, thr_a3)
auc_l_a3 = roc_auc_score(test_yl, score_a3)
comp_a3 = (auc_l_a3 + roc_auc_score(test_y, score_a3) + m_a3["f1"] + m_a3["acc"] + (1-m_a3["fpr"]))/5
log(f"A3(方差归一化): 综合={comp_a3:.4f} F1={m_a3['f1']:.4f} FPR={m_a3['fpr']:.4f} AUC_l={auc_l_a3:.4f}")

# A4: 各传感器单独AUC，找最有区分力的
log("\n各传感器单独AUC:")
sensor_aucs = []
for s in range(14):
    s_score = test_sq_sensor[:, s]
    s_auc = roc_auc_score(test_yl, s_score)
    s_auc_full = roc_auc_score(test_y, s_score)
    sensor_aucs.append((s, s_auc, s_auc_full))
    log(f"  传感器{s}({adapter.var_names()[0][s]}): AUC_late={s_auc:.4f} AUC_full={s_auc_full:.4f}")
sensor_aucs.sort(key=lambda x: -x[1])
log(f"  最优传感器: {sensor_aucs[0]}")

# ========== 改进C：工况自适应阈值 ==========
log("\n=== 改进C：工况自适应阈值 ===")

# C1: 按工况分位数设阈值（K-means聚类工况）
from sklearn.cluster import KMeans
all_conds = np.concatenate([val_conds, test_conds])
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10).fit(all_conds)
val_clusters = kmeans.predict(val_conds)
test_clusters = kmeans.predict(test_conds)

# 每个工况簇的P99阈值
thresholds_c1 = {}
for c in range(5):
    mask = val_clusters == c
    if mask.sum() > 10:
        thresholds_c1[c] = np.percentile(val_scores_max[mask], 99)
    else:
        thresholds_c1[c] = np.percentile(val_scores_max, 99)  # fallback
    log(f"  簇{c}: n_val={mask.sum()} P99={thresholds_c1[c]:.6f}")

# 应用工况自适应阈值
pred_c1 = np.zeros(len(test_scores_max), dtype=bool)
for c in range(5):
    mask = test_clusters == c
    pred_c1[mask] = test_scores_max[mask] > thresholds_c1[c]

TP_c1 = int(np.sum(pred_c1 & test_y)); FP_c1 = int(np.sum(pred_c1 & ~test_y))
FN_c1 = int(np.sum(~pred_c1 & test_y)); TN_c1 = int(np.sum(~pred_c1 & ~test_y))
f1_c1 = 2*TP_c1/(2*TP_c1+FP_c1+FN_c1) if 2*TP_c1+FP_c1+FN_c1>0 else 0
fpr_c1 = FP_c1/(FP_c1+TN_c1) if FP_c1+TN_c1>0 else 0
acc_c1 = (TP_c1+TN_c1)/(TP_c1+FP_c1+FN_c1+TN_c1)
comp_c1 = (auc_l + auc_f + f1_c1 + acc_c1 + (1-fpr_c1))/5
log(f"C1(工况自适应阈值): 综合={comp_c1:.4f} F1={f1_c1:.4f} FPR={fpr_c1:.4f} acc={acc_c1:.4f}")

# C2: 工况自适应 + 注意力加权score组合
pred_c2 = np.zeros(len(score_a3), dtype=bool)
for c in range(5):
    mask = test_clusters == c
    val_mask = val_clusters == c
    if val_mask.sum() > 10:
        thr_c = np.percentile(val_score_a3[val_mask], 99)
    else:
        thr_c = np.percentile(val_score_a3, 99)
    pred_c2[mask] = score_a3[mask] > thr_c

TP_c2 = int(np.sum(pred_c2 & test_y)); FP_c2 = int(np.sum(pred_c2 & ~test_y))
FN_c2 = int(np.sum(~pred_c2 & test_y)); TN_c2 = int(np.sum(~pred_c2 & ~test_y))
f1_c2 = 2*TP_c2/(2*TP_c2+FP_c2+FN_c2) if 2*TP_c2+FP_c2+FN_c2>0 else 0
fpr_c2 = FP_c2/(FP_c2+TN_c2) if FP_c2+TN_c2>0 else 0
acc_c2 = (TP_c2+TN_c2)/(TP_c2+FP_c2+FN_c2+TN_c2)
comp_c2 = (auc_l_a3 + roc_auc_score(test_y, score_a3) + f1_c2 + acc_c2 + (1-fpr_c2))/5
log(f"C2(A3+C1组合): 综合={comp_c2:.4f} F1={f1_c2:.4f} FPR={fpr_c2:.4f} acc={acc_c2:.4f}")

# ========== 汇总 ==========
log(f"\n{'='*60}")
log(f"全部方案对比")
log(f"{'='*60}")
log(f"基准(max_P99):       综合={comp_base:.4f} F1={m_base['f1']:.4f} FPR={m_base['fpr']:.4f}")
log(f"A1(逆误差加权):       综合={comp_a1:.4f} F1={m_a1['f1']:.4f} FPR={m_a1['fpr']:.4f}")
for k in [3,5,7]:
    log(f"A2(top{k}):            综合={comp_ak:.4f}")
log(f"A3(方差归一化):       综合={comp_a3:.4f} F1={m_a3['f1']:.4f} FPR={m_a3['fpr']:.4f}")
log(f"C1(工况自适应阈值):   综合={comp_c1:.4f} F1={f1_c1:.4f} FPR={fpr_c1:.4f}")
log(f"C2(A3+C1组合):        综合={comp_c2:.4f} F1={f1_c2:.4f} FPR={fpr_c2:.4f}")

log(f"\nDONE")
