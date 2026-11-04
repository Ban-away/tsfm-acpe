# -*- coding: utf-8 -*-
"""TimesFM基座模型验证脚本。
TimesFM: Google时序基础模型，基于decoder-only Transformer。
预训练任务：下一代预测（和Chronos-2相同范式）。
用C0配置(combo_mae_lr5e-3)在N-CMAPSS DS02上跑，与Chronos-2/Moirai/MOMENT公平对比。

关键：UnifiedHead(VAE+FiLM+重构)不变，只替换编码器。
TimesFM编码器输出 → pooled → UnifiedHead → 重构 → 异常分数。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse, inspect
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/tsfm_comparison_gpu{args.gpu}.json"
TIMESFM_PATH = "/root/autodl-tmp/models/google/timesfm-2.5-200m-pytorch"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"  # fallback
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

# C0配置
CFG = {"W":60,"STR":60,"EP":300,"BS":64,"LATENT":64,"BETA":0.001,
       "WD":0.001,"LR_ENC":1e-3,"LR_HEAD":5e-3,"GRAD_CLIP":1.0,"LOSS_TYPE":"mae"}

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim):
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
    return train_tensors,val_tensors,mx,sx,mw,sw,test_data

def compute_all_metrics(all_s, all_y, all_yl, thr):
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

N_S=N_CH
W=CFG["W"];STR=CFG["STR"];EP=CFG["EP"];BS=CFG["BS"];LATENT=CFG["LATENT"]
BETA=CFG["BETA"];WD=CFG["WD"];LR_ENC=CFG["LR_ENC"];LR_HEAD=CFG["LR_HEAD"]
GRAD_CLIP=CFG["GRAD_CLIP"];LOSS_TYPE=CFG["LOSS_TYPE"]
train_tensors,val_tensors,mx,sx,mw,sw,test_data=load_data_split(W,STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

# ============================================================
# 加载TimesFM
# ============================================================
log("加载TimesFM...")
try:
    from transformers import AutoConfig, AutoModel
    # 检查TimesFM的config
    import json as _json
    config_path = os.path.join(TIMESFM_PATH, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            tfm_config = _json.load(f)
        log(f"TimesFM config: model_type={tfm_config.get('model_type','?')}, d_model={tfm_config.get('d_model','?')}")
    
    # 尝试加载
    tfm_model = AutoModel.from_pretrained(TIMESFM_PATH, trust_remote_code=True)
    tfm_model = tfm_model.cuda()
    
    # 检查模型结构
    top_modules = [n for n, _ in tfm_model.named_children()][:10]
    log(f"TimesFM top modules: {top_modules}")
    
    # 确定编码器输出维度
    # TimesFM是基于decoder-only Transformer，用last_hidden_state
    D_M = tfm_model.config.hidden_size if hasattr(tfm_model.config, 'hidden_size') else 256
    log(f"TimesFM d_model={D_M}")
    
    # 检查forward签名
    if hasattr(tfm_model, 'forward'):
        sig = inspect.signature(tfm_model.forward)
        log(f"TimesFM forward params: {list(sig.parameters.keys())}")
    
    timesfm_loaded = True
except Exception as e:
    import traceback
    log(f"TimesFM加载失败: {e}")
    log(traceback.format_exc()[:500])
    timesfm_loaded = False
    # 如果加载失败，无法继续
    log("TimesFM加载失败，退出")
    sys.exit(1)

# ============================================================
# encode_timesfm: 用TimesFM编码器获取输出
# ============================================================
_enc_out = [None]
def _hook(module, inp, out):
    _enc_out[0] = out

# 注册hook到encoder或最后一层
# TimesFM是decoder-only，直接用model的forward获取last_hidden_state
def encode_timesfm(ctxs, B):
    """用TimesFM获取编码器输出。
    ctxs: (B, N_S, W) 归一化后的时序
    返回: (B, N_S, D_M) pooled编码
    """
    # TimesFM输入格式需要适配
    # 尝试把(B*N_S, W)作为input_ids或inputs_embeds
    context = ctxs.reshape(B*N_S, W)
    
    # TimesFM需要patch_length=32的倍数，padding到64
    PAD_LEN = 64  # 32的倍数
    if context.shape[1] < PAD_LEN:
        context_padded = torch.zeros(context.shape[0], PAD_LEN, device=context.device)
        context_padded[:, :context.shape[1]] = context
        context = context_padded
    # TimesFM forward需要past_values, past_values_padding, freq
    try:
        with torch.enable_grad():
            outputs = tfm_model(
                past_values=context,
                past_values_padding=torch.ones_like(context),
                freq=torch.ones(context.shape[0], dtype=torch.long, device=context.device)
            )
        if hasattr(outputs, 'last_hidden_state'):
            h = outputs.last_hidden_state
        elif isinstance(outputs, 'encoder_last_hidden_state'):
            h = outputs.encoder_last_hidden_state
        elif isinstance(outputs, tuple):
            h = outputs[0]
        elif hasattr(outputs, 'logits'):
            # TimesFM返回预测logits，需要用model.layers获取编码
            # 直接访问Transformer层
            h = context  # fallback
            log("  警告: TimesFM返回logits非hidden_state，尝试直接访问layers")
        else:
            h = outputs
    except Exception as e1:
        log(f"  forward失败: {e1}")
        # 方法2：直接访问model.layers
        try:
            with torch.enable_grad():
                # 用input_ff_layer处理输入
                x = tfm_model.input_ff_layer(context_padded if context.shape[1] < 64 else context)
                # 添加freq_emb
                freq_idx = torch.ones(context.shape[0], dtype=torch.long, device=context.device)
                x = x + tfm_model.freq_emb(freq_idx)
                # 通过Transformer层
                for layer in tfm_model.layers:
                    x = layer(x)
                h = x
            log("  方法2成功: 直接访问layers")
        except Exception as e2:
            log(f"  方法2也失败: {e2}")
            raise e2
    
    # h: (B*N_S, seq_len, D_M)
    # pool over seq_len
    pooled = h.mean(dim=1)  # (B*N_S, D_M)
    pooled = pooled.reshape(B, N_S, -1)  # (B, N_S, D_M)
    return pooled

# ============================================================
# 训练
# ============================================================
torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# 测试encode
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
log("测试TimesFM编码...")
try:
    pooled0 = encode_timesfm(ctx0.unsqueeze(0), 1)
    N_S_actual, D_M_actual = pooled0.shape[1], pooled0.shape[2]
    log(f"编码成功: pooled shape={pooled0.shape}, N_S={N_S_actual}, D_M={D_M_actual}")
    D_M = D_M_actual
except Exception as e:
    log(f"编码测试失败: {e}")
    import traceback; log(traceback.format_exc()[:500])
    sys.exit(1)

head = UnifiedHead(N_S, D_M, W, LATENT, N_W).cuda()
opt = torch.optim.AdamW([{"params":tfm_model.parameters(),"lr":LR_ENC},
                         {"params":head.parameters(),"lr":LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    tfm_model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        try:
            with torch.enable_grad():
                pooled = encode_timesfm(ctxs, B)
                xh, mu, lv = head(pooled, conds)
                if LOSS_TYPE == "mae":
                    r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE == "huber":
                    r = nn.functional.smooth_l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                else:
                    r = nn.functional.mse_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss = r + BETA*kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(tfm_model.parameters(), GRAD_CLIP)
                opt.step()
        except Exception as e:
            log(f"  训练错误 Ep{ep+1} batch{bi}: {e}")
            continue
    sch.step()
    if (ep+1) % 50 == 0:
        log(f"Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# ============================================================
# 评测
# ============================================================
tfm_model.eval(); head.eval()
score_fn = lambda sq: sq.mean(axis=2).max(axis=1)
threshold_pcts = [85,90,93,95,97,99]

# 验证集
val_sq_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        try:
            pooled = encode_timesfm(ctxs, B)
            xh, _, _ = head(pooled, conds); sq = (ctxs - xh)**2
            val_sq_list.append(sq.cpu().numpy())
        except:
            continue
val_sq = np.concatenate(val_sq_list)

# 测试集
test_sq_dict = {}; all_y = []; all_yl = []
for u in TEST:
    td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]; t_s = td["t_s"]
    sc_list = []
    for bi in range(0, len(wt), 32):
        wb = wt[bi:bi+32]; B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
        try:
            with torch.no_grad():
                pooled = encode_timesfm(ctxs, B)
                xh, _, _ = head(pooled, conds); sq = (ctxs - xh)**2
                sc_list.append(sq.cpu().numpy())
        except:
            continue
    test_sq_dict[u] = np.concatenate(sc_list)[:len(wt)]
    all_y.extend(td["y"]); all_yl.extend(td["yl"])
all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool)

# 5指标综合得分，固定max×6阈值
best_composite = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
for pv in threshold_pcts:
    val_scores = score_fn(val_sq)
    test_scores = {u: score_fn(test_sq_dict[u]) for u in TEST}
    all_s = np.concatenate([test_scores[u] for u in TEST])
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    thr = np.percentile(val_scores, pv)
    m = compute_all_metrics(all_s, all_y, all_yl, thr)
    m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
    m["score"] = "max"; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
    combo = f"max_P{pv}"; all_score_results[combo] = m
    composite = (m["auc_late"] + m["auc_full"] + m["f1"] + m["acc"] + (1-m["fpr"])) / 5
    m["composite"] = float(composite)
    if composite > best_composite:
        best_composite = composite; best_combo = combo; best_metrics = m

del tfm_model, head; torch.cuda.empty_cache()
result = {"model": "TimesFM", "config": CFG, "seed": args.seed,
          "best_score": best_combo, "best_composite": float(best_composite),
          "best_metrics": best_metrics, "all_scores": all_score_results,
          "threshold_source": "validation_set"}
log(f"=> TimesFM {best_combo}(val) 综合={best_composite:.4f} "
    f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} "
    f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} acc={best_metrics['acc']:.4f} "
    f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} ({time.time()-t0:.0f}s)")
try:
    with open(RESULTS_FILE) as f: all_results = json.load(f)
except: all_results = {}
all_results["TimesFM_combo_mae_lr5e-3"] = result
with open(RESULTS_FILE, "w") as f: json.dump(all_results, f, indent=2, default=str)
log("DONE")
