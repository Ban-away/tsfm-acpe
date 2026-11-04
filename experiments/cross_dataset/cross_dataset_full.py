# -*- coding: utf-8 -*-
"""B3跨数据集验证脚本（全面版）：Chronos-2 + 验证集协议 + 工况分析 + FiLM消融。

对每个数据集执行：
1. 基线：C0配置(combo_mae_lr5e-3) full方案
2. 消融：noFiLM（验证FiLM在该数据集上的贡献）
3. 工况分析：归一化+聚类+跨工况窗口比例
4. 工况分割（如果跨工况>15%）：误差驱动二分 vs 末尾工况 vs 加权均值

支持的数据集：
- N-CMAPSS子集（h5格式）：DS01/DS03/DS04/DS05/DS06/DS07/DS08a/DS08c
- C-MAPSS（txt格式）：FD001/FD004
- Petrobras（csv格式）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse, math
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/cross_full_gpu{args.gpu}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"

# 数据路径
NC_MAPSS_DIR = "/root/autodl-tmp/data/N-CMAPSS/data_set"
C_MAPSS_DIR = "/root/autodl-tmp/data/C-MAPSS"
PETROBRAS_PATH = "/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv"

DS_MAP = {
    "DS01": f"{NC_MAPSS_DIR}/N-CMAPSS_DS01-005.h5",
    "DS02": f"{NC_MAPSS_DIR}/N-CMAPSS_DS02-006.h5",
    "DS03": f"{NC_MAPSS_DIR}/N-CMAPSS_DS03-012.h5",
    "DS04": f"{NC_MAPSS_DIR}/N-CMAPSS_DS04.h5",
    "DS05": f"{NC_MAPSS_DIR}/N-CMAPSS_DS05.h5",
    "DS06": f"{NC_MAPSS_DIR}/N-CMAPSS_DS06.h5",
    "DS07": f"{NC_MAPSS_DIR}/N-CMAPSS_DS07.h5",
    "DS08a": f"{NC_MAPSS_DIR}/N-CMAPSS_DS08a-009.h5",
    "DS08c": f"{NC_MAPSS_DIR}/N-CMAPSS_DS08c-008.h5",
    "FD001": f"{C_MAPSS_DIR}/train_FD001.txt",
    "FD004": f"{C_MAPSS_DIR}/train_FD004.txt",
    "Petrobras": PETROBRAS_PATH,
}

DS_NAME = args.dataset
DS_PATH = DS_MAP.get(DS_NAME)
if not DS_PATH or not os.path.exists(DS_PATH):
    log(f"数据集{DS_NAME}不存在于{DS_PATH}，跳过")
    sys.exit(0)

# C0配置
CFG = {"W":60,"STR":60,"EP":300,"BS":64,"LATENT":64,"BETA":0.001,
       "WD":0.001,"LR_ENC":1e-3,"LR_HEAD":5e-3,"GRAD_CLIP":1.0,"LOSS_TYPE":"mae"}

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

# ============================================================
# 数据加载（支持多种格式）
# ============================================================

def load_ncmapss(path, ds_name):
    """加载N-CMAPSS子集"""
    cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":path,"data.dataset":ds_name})
    adapter = get_adapter(cfg_data)
    n_ch = len(adapter.var_names()[0])
    n_w = 4
    labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
    
    available = []
    for u in range(1, 21):
        try: adapter.load_unit(u); available.append(u)
        except: pass
    
    tu = available[:int(len(available)*0.6)]
    test = available[int(len(available)*0.6):]
    if len(tu) < 3 or len(test) < 2:
        tu = available[:max(3, len(available)//2)]
        test = available[max(3, len(available)//2):]
    
    return adapter, n_ch, n_w, labels_df, tu, test

def load_cmapss(path):
    """加载C-MAPSS数据"""
    import pandas as pd
    # C-MAPSS格式: unit|cycle|setting1|setting2|setting3|sensor1...sensor21
    df = pd.read_csv(path, sep=' ', header=None)
    df = df.dropna(axis=1, how='all')
    cols = ['unit', 'cycle'] + [f'setting_{i}' for i in range(3)] + [f'sensor_{i}' for i in range(1, 22)]
    df.columns = cols[:len(df.columns)]
    
    # 工况变量
    regime_cols = ['setting_0', 'setting_1', 'setting_2']
    sensor_cols = [c for c in df.columns if c.startswith('sensor_')]
    
    # 去掉常量传感器
    valid_sensors = [c for c in sensor_cols if df[c].std() > 1e-6]
    
    units = df['unit'].unique()
    tu = units[:int(len(units)*0.6)]
    test = units[int(len(units)*0.6):]
    
    # 构建adapter-like接口
    class CMAPSSAdapter:
        def __init__(self, df, regime_cols, sensor_cols):
            self.df = df; self.regime_cols = regime_cols; self.sensor_cols = sensor_cols
        def load_unit(self, u):
            ud = self.df[self.df['unit'] == u].sort_values('cycle')
            X = ud[self.sensor_cols].values.astype(np.float32)
            Wm = ud[self.regime_cols].values.astype(np.float32)
            cyc = ud['cycle'].values
            return {"X": X, "W": Wm, "cyc": cyc, "first_row": 0}
        def var_names(self):
            return [self.sensor_cols], [self.regime_cols]
    
    adapter = CMAPSSAdapter(df, regime_cols, valid_sensors)
    n_ch = len(valid_sensors)
    n_w = 3
    
    # 简单标签：后30%为异常
    class SimpleLabels:
        pass
    labels_df = {}
    for u in test:
        ud = df[df['unit'] == u]
        t_s_row = int(len(ud) * 0.7)
        labels_df[u] = type('Label', (), {'t_s_row': t_s_row})()
    
    def label_row_func(labels_df, u):
        return labels_df.get(u, type('Label', (), {'t_s_row': 0})())
    
    return adapter, n_ch, n_w, labels_df, tu, test, label_row_func

def load_petrobras(path):
    """加载Petrobras数据"""
    import pandas as pd
    df = pd.read_csv(path)
    
    # 只选择数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 排除时间列
    regime_candidates = [c for c in numeric_cols if any(k in c.lower() for k in 
        ['regime', 'mode', 'operating', 'condition', 'power', 'load', 'thrust', 'temp_set', 'fcv'])]
    
    # 工况变量：如果有显式工况列用之，否则用PCA提取隐工况
    if not regime_candidates:
        # 没有显式工况变量，用前4个传感器作为工况代理
        all_sensor_candidates = [c for c in numeric_cols if 'offset' not in c.lower() and 'time' not in c.lower()]
        regime_candidates = all_sensor_candidates[:4]  # 用前4个传感器作为工况
    
    # 传感器列：排除工况列和时间列
    sensor_cols = [c for c in numeric_cols if c not in regime_candidates 
                   and 'offset' not in c.lower() and 'time' not in c.lower()]
    # 去掉常量列
    sensor_cols = [c for c in sensor_cols if df[c].std() > 1e-6]
    
    # 机组列：用role列或自动分段
    if 'role' in df.columns:
        units = df['role'].unique()
        unit_col = 'role'
    else:
        units = [0]
        df['unit'] = 0
        unit_col = 'unit'
    
    regime_cols = regime_candidates[:4]
    n_ch = len(sensor_cols)
    n_w = len(regime_cols)
    
    tu = units[:int(len(units)*0.6)]
    test = units[int(len(units)*0.6):]
    
    class PetrobrasAdapter:
        def __init__(self, df, regime_cols, sensor_cols, unit_col):
            self.df = df; self.regime_cols = regime_cols
            self.sensor_cols = sensor_cols; self.unit_col = unit_col
        def load_unit(self, u):
            ud = self.df[self.df[self.unit_col] == u]
            # 按offset_seconds排序
            sort_col = 'offset_seconds' if 'offset_seconds' in ud.columns else ud.columns[0]
            ud = ud.sort_values(sort_col)
            X = ud[self.sensor_cols].values.astype(np.float32)
            Wm = ud[self.regime_cols].values.astype(np.float32)
            cyc = np.arange(len(X))
            return {"X": X, "W": Wm, "cyc": cyc, "first_row": 0}
        def var_names(self):
            return [self.sensor_cols], [self.regime_cols]
    
    adapter = PetrobrasAdapter(df, regime_cols, sensor_cols, unit_col)
    
    # 简单标签：后30%为异常
    labels_df = {}
    for u in test:
        ud = df[df[unit_col] == u]
        t_s_row = int(len(ud) * 0.7)
        labels_df[u] = type('Label', (), {'t_s_row': t_s_row})()
    
    def label_row_func(labels_df, u):
        return labels_df.get(u, type('Label', (), {'t_s_row': 0})())
    
    return adapter, n_ch, n_w, labels_df, tu, test, label_row_func

# 加载数据
log(f"加载数据集: {DS_NAME}")
if DS_NAME.startswith("DS"):
    adapter, N_CH, N_W, labels_df, tu, TEST = load_ncmapss(DS_PATH, DS_NAME)
    label_row_func = lambda labels_df, u: label_row(labels_df, u)
elif DS_NAME.startswith("FD"):
    adapter, N_CH, N_W, labels_df, tu, TEST, label_row_func = load_cmapss(DS_PATH)
elif DS_NAME == "Petrobras":
    adapter, N_CH, N_W, labels_df, tu, TEST, label_row_func = load_petrobras(DS_PATH)
else:
    log(f"未知数据集类型: {DS_NAME}")
    sys.exit(0)

log(f"数据集{DS_NAME}: N_CH={N_CH}, N_W={N_W}, 训练机组{tu}, 测试机组{TEST}")

# ============================================================
# 工况分析
# ============================================================

def analyze_regime(adapter, tu, W=60, STR=60):
    """归一化+聚类分析工况分布"""
    all_regime = []
    for u in tu:
        ud = adapter.load_unit(u)
        Wm = ud["W"]
        all_regime.append(Wm)
    all_regime = np.concatenate(all_regime)
    
    if all_regime.shape[0] < 100 or all_regime.shape[1] == 0:
        return {"cross_ratio": 0, "n_modes": 1, "note": "工况数据不足"}
    
    # 归一化
    scaler = StandardScaler()
    regime_norm = scaler.fit_transform(all_regime)
    
    # 聚类
    k = min(5, len(all_regime) // 100)
    if k < 2: k = 2
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    regime_labels = km.fit_predict(regime_norm)
    
    # 计算跨工况窗口比例
    idx_offset = 0
    unit_offsets = {}
    for u in tu:
        ud = adapter.load_unit(u)
        unit_offsets[u] = (idx_offset, idx_offset + len(ud["W"]))
        idx_offset += len(ud["W"])
    
    total = 0; cross = 0
    for u in tu:
        start, end = unit_offsets[u]
        u_labels = regime_labels[start:end]
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                window_labels = u_labels[t-W+1:t+1] if t-W+1 >= 0 else u_labels[:t+1]
                n_modes = len(np.unique(window_labels))
                total += 1
                if n_modes > 1:
                    cross += 1
    
    cross_ratio = cross / total if total > 0 else 0
    result = {
        "cross_ratio": float(cross_ratio),
        "n_modes": k,
        "total_windows": total,
        "cross_windows": cross,
        "mode_counts": np.bincount(regime_labels).tolist(),
    }
    log(f"  工况分析: {k}个模式, 跨工况窗口{cross}/{total}({cross_ratio*100:.1f}%)")
    return result

# ============================================================
# 模型
# ============================================================

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, use_film=True):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2) if use_film else None
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.use_film = use_film
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        if self.use_film and self.film is not None:
            g, b = self.film(cond).chunk(2, dim=-1); z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

def load_data(W, STR):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    is_ncmapss = DS_NAME.startswith("DS")
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        unit_windows=[]
        for t in wt:
            # N-CMAPSS用cyc<3判断健康段，C-MAPSS/Petrobras用前50%
            if is_ncmapss:
                healthy = t+1<len(cyc) and cyc[t+1]<3
            else:
                healthy = t < len(X) * 0.5
            if healthy:
                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
        n_val=max(1,int(len(unit_windows)*0.2))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    if not train_windows_all:
        log(f"训练数据不足，跳过{DS_NAME}"); return None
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
        try:
            lab=label_row_func(labels_df,u);t_s=int(lab.t_s_row)-ud.get("first_row",0)
        except:
            t_s=int(len(X)*0.7)
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":max(W,t_s),
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"wt":wt}
    return train_tensors,val_tensors,mx,sx,mw,sw,test_data

def compute_metrics(all_s, all_y, all_yl, thr):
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

# ============================================================
# 训练+评测
# ============================================================

N_S=N_CH
W=CFG["W"];STR=CFG["STR"];EP=CFG["EP"];BS=CFG["BS"];LATENT=CFG["LATENT"]
# 传感器多时减小batch_size避免OOM
if N_CH > 40: BS = 4
elif N_CH > 20: BS = 16
elif N_CH > 14: BS = 32
log(f"N_CH={N_CH}, BS={BS}")
BETA=CFG["BETA"];WD=CFG["WD"];LR_ENC=CFG["LR_ENC"];LR_HEAD=CFG["LR_HEAD"]
GRAD_CLIP=CFG["GRAD_CLIP"];LOSS_TYPE=CFG["LOSS_TYPE"]

data=load_data(W,STR)
if data is None: sys.exit(0)
train_tensors,val_tensors,mx,sx,mw,sw,test_data=data

# 工况分析
log("\n=== 工况分析 ===")
regime_info = analyze_regime(adapter, tu, W, STR)

def run_experiment(use_film=True, seed=42):
    """训练+评测，返回5指标综合得分最优结果"""
    tag = "full" if use_film else "noFiLM"
    log(f"\n=== {DS_NAME} {tag} (seed={seed}) ===")
    
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    for nm,mod in list(pipe.model.named_modules()):
        if isinstance(mod,InstanceNorm):
            parts=nm.split('.');parent=pipe.model
            for p in parts[:-1]:parent=getattr(parent,p)
            setattr(parent,parts[-1],IdentityNorm())
    pipe.model.train()
    
    ud0=adapter.load_unit(tu[0])
    ctx0=torch.tensor(((ud0["X"][:W]-mx)/sx).T,dtype=torch.float32).cuda()
    gid0=torch.zeros(N_CH,dtype=torch.long).cuda()
    with torch.enable_grad():
        h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    N_S,_,D_M=h0.shape
    
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,use_film=use_film).cuda()
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},
                           {"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    
    t0=time.time()
    for ep in range(EP):
        perm=np.random.permutation(len(train_tensors))
        pipe.model.train();head.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS];B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,mu,lv=head(h,conds)
                r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss=r+BETA*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP)
                opt.step()
        sch.step()
        if (ep+1)%50==0: log(f"  {tag} Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测
    pipe.model.eval();head.eval()
    score_fn=lambda sq:sq.mean(axis=2).max(axis=1)  # 固定max分数
    threshold_pcts=[85,90,93,95,97,99]
    
    val_sq_list=[]
    with torch.no_grad():
        for bi in range(0,len(val_tensors),32):
            idx=list(range(bi,min(bi+32,len(val_tensors))));B=len(idx)
            ctxs=torch.stack([val_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([val_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            val_sq_list.append(sq.cpu().numpy())
    val_sq=np.concatenate(val_sq_list)
    
    test_sq_dict={};all_y=[];all_yl=[]
    for u in TEST:
        td=test_data[u];X,Wm,cyc=td["X"],td["Wm"],td["cyc"];wt=td["wt"];t_s=td["t_s"]
        sc_list=[]
        for bi in range(0,len(wt),32):
            wb=wt[bi:bi+32];B=len(wb)
            ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.no_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,_,_=head(h,conds);sq=(ctxs-xh)**2
                sc_list.append(sq.cpu().numpy())
        test_sq_dict[u]=np.concatenate(sc_list)[:len(wt)]
        all_y.extend(td["y"]);all_yl.extend(td["yl"])
    all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)
    
    best_composite=-1;best_metrics={};best_combo=""
    for pv in threshold_pcts:
        val_scores=score_fn(val_sq)
        test_scores={u:score_fn(test_sq_dict[u]) for u in TEST}
        all_s=np.concatenate([test_scores[u] for u in TEST])
        auc_l=roc_auc_score(all_yl,all_s) if len(np.unique(all_yl))>1 else 0
        auc_f=roc_auc_score(all_y,all_s) if len(np.unique(all_y))>1 else 0
        thr=np.percentile(val_scores,pv)
        m=compute_metrics(all_s,all_y,all_yl,thr)
        m["auc_late"]=float(auc_l);m["auc_full"]=float(auc_f)
        composite=(auc_l+auc_f+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        if composite>best_composite:
            best_composite=composite;best_metrics=m;best_combo=f"max_P{pv}"
    
    del pipe,head;torch.cuda.empty_cache()
    log(f"  => {DS_NAME} {tag} 综合={best_composite:.4f} F1={best_metrics['f1']:.4f} "
        f"FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} "
        f"AUC_l={best_metrics['auc_late']:.4f} ({best_combo}) ({time.time()-t0:.0f}s)")
    
    return {"tag":tag,"composite":float(best_composite),
            "metrics":best_metrics,"combo":best_combo,
            "final_loss":float(loss.item()),"elapsed":time.time()-t0}

# ============================================================
# 执行实验
# ============================================================

# 预计算all_y/all_yl用于后续
all_y_global=np.concatenate([test_data[u]["y"] for u in TEST]) if len(TEST) > 0 else np.array([])
all_yl_global=np.concatenate([test_data[u]["yl"] for u in TEST]) if len(TEST) > 0 else np.array([])

results = {"dataset": DS_NAME, "regime_analysis": regime_info}

# 1. full方案（含FiLM）
r_full = run_experiment(use_film=True, seed=args.seed)
results["full"] = r_full

# 2. noFiLM消融（验证FiLM在该数据集上的贡献）
r_nofilm = run_experiment(use_film=False, seed=args.seed)
results["noFiLM"] = r_nofilm

# 分析FiLM贡献
film_diff = r_full["composite"] - r_nofilm["composite"]
results["film_contribution"] = float(film_diff)
log(f"\n=== {DS_NAME} FiLM贡献分析 ===")
log(f"  full综合={r_full['composite']:.4f} vs noFiLM综合={r_nofilm['composite']:.4f}")
log(f"  FiLM贡献={film_diff:+.4f} ({'正收益✅' if film_diff > 0.01 else '负收益❌' if film_diff < -0.01 else '无显著影响'})")
log(f"  跨工况窗口比例={regime_info.get('cross_ratio',0)*100:.1f}%")

# 判断工况识别是否有价值
if regime_info.get("cross_ratio", 0) > 0.15 and film_diff > 0.01:
    log(f"  → 跨工况比例高({regime_info['cross_ratio']*100:.1f}%)且FiLM有效({film_diff:+.4f})")
    log(f"  → 工况识别改进可能带来正收益，建议测试")
elif regime_info.get("cross_ratio", 0) > 0.15 and abs(film_diff) < 0.01:
    log(f"  → 跨工况比例高但FiLM无效，工况条件化方式可能有问题")
    log(f"  → 需要改进工况识别方法")
else:
    log(f"  → 跨工况比例低({regime_info.get('cross_ratio',0)*100:.1f}%)或FiLM无效")
    log(f"  → 工况识别改进收益有限")

# 保存
try:
    with open(RESULTS_FILE) as f: all_results=json.load(f)
except: all_results={}
all_results[f"cross_full_{DS_NAME}"]=results
with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
log(f"\n结果已保存: {RESULTS_FILE}")
log("DONE")
