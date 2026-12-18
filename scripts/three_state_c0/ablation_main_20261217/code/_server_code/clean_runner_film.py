# -*- coding: utf-8 -*-
"""跨数据集统一口径 runner —— 框架与主实验一致：UnifiedHead+FiLM+IdentityNorm，max/验证P99/paper5_full+双AUC。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--W", type=int, default=60)
parser.add_argument("--EP", type=int, default=300)
parser.add_argument("--BS", type=int, default=64)
parser.add_argument("--n_sensors", type=int, default=14)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--agg", type=str, default="max", choices=["max","mean"])
parser.add_argument("--pct", type=int, default=99)
parser.add_argument("--no-film", action="store_true")
args = parser.parse_args()
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = args.W; STR = W; EP = args.EP; BS = args.BS
LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0; DROP = 0.2
PRIMARY_PCT = args.pct

# ===== 数据加载：每组返回 (X, y, cond)；cond=None 表示无合法工况 =====
def load_fd(fd_num):
    fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
    rows = []
    with open(fp) as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 26:
                rows.append([int(p[0])] + [float(x) for x in p[2:5]] + [float(x) for x in p[5:26]])
    df = pd.DataFrame(rows)
    eng_col = df.columns[0]; cond_cols = list(df.columns[1:4]); sensor_cols = list(df.columns[4:])
    var = df[sensor_cols].var(); good = [c for c in sensor_cols if var[c] > 1e-8]
    groups = {}
    for eng in df[eng_col].unique():
        g = df[df[eng_col] == eng]
        Xg = np.nan_to_num(g[good].values.astype(np.float32))
        Cg = np.nan_to_num(g[cond_cols].values.astype(np.float32))
        n = len(Xg); y = np.zeros(n, dtype=int); y[int(n*0.7):] = 1
        groups[eng] = (Xg, y, Cg)
    return groups, len(good), 3, f"C-MAPSS FD00{fd_num}"

def load_skab():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
    groups = {}
    for fp in csvs:
        df = pd.read_csv(fp, sep=";")
        cols = [c for c in df.columns if c not in ["datetime","anomaly","changepoint","Voltage"] and df[c].dtype in ["float64","int64","float32","int32"]]
        Xg = np.nan_to_num(df[cols].values.astype(np.float32))
        Cg = np.nan_to_num(df[["Voltage"]].values.astype(np.float32)) if "Voltage" in df.columns else None
        y = df["anomaly"].fillna(0).astype(int).values if "anomaly" in df.columns else np.zeros(len(df), dtype=int)
        groups[os.path.basename(fp)] = (Xg, y, Cg)
    return groups, len(cols), 1, "SKAB valve1"

def load_uci525_noco():
    files = sorted(glob.glob("/root/autodl-tmp/data/gt_industrial/uci525/gt_201*.csv"))
    dfs = [pd.read_csv(f) for f in files]; df = pd.concat(dfs, ignore_index=True)
    co = df["CO"].values; co_thr = np.percentile(co, 95); labels_full = (co > co_thr).astype(int)
    cond_cols = ["AT","AP","AH"]
    cols = [c for c in df.columns if c not in ["CO","NOX"]+cond_cols and df[c].dtype in ["float64","int64","float32","int32"]]
    groups = {}
    for i, f in enumerate(files):
        n0 = sum(len(d) for d in dfs[:i]); n1 = n0 + len(dfs[i])
        Xg = np.nan_to_num(df[cols].values[n0:n1].astype(np.float32))
        Cg = np.nan_to_num(df[cond_cols].values[n0:n1].astype(np.float32))
        groups[os.path.basename(f)] = (Xg, labels_full[n0:n1], Cg)
    return groups, len(cols), 3, "UCI525 no-CO"

def load_fdi():
    FDI_DIR = "/root/autodl-tmp/data/FDI-Bench/DS04/parquet"
    OBS = [c for c in pd.read_parquet(f"{FDI_DIR}/train.parquet").columns if c.endswith("_obs")]
    CC = ["XM","ALT","DTISA","EPR"]; groups = {}
    for split in ["train","test"]:
        d = pd.read_parquet(f"{FDI_DIR}/{split}.parquet")
        d["fon"] = ((d.fault_a_on+d.fault_b_on+d.fault_c_on)>0).astype(int)
        for eid, grp in d.groupby("engine_id"):
            grp = grp.sort_values("flight_cycle")
            Xg = np.nan_to_num(grp[OBS].to_numpy(np.float32)); Cg = np.nan_to_num(grp[CC].to_numpy(np.float32))
            groups[f"{split}_eng_{eid}"] = (Xg, grp.fon.to_numpy(int), Cg)
    return groups, len(OBS), 4, "FDI-DS04"

def load_zenodo(idx):
    xl = pd.ExcelFile("/root/autodl-tmp/data/gt_industrial/zenodo/Data_repositry.xlsx", engine="openpyxl")
    df = xl.parse(xl.sheet_names[idx])
    for c in df.columns:
        try: df[c] = pd.to_numeric(df[c], errors="coerce")
        except: pass
    numcols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32","int32"]]
    cond_cols = [c for c in numcols if "Ambient" in c or "Humidity" in c or "Dew" in c]
    sens_cols = [c for c in numcols if c not in cond_cols]
    X = np.nan_to_num(df[sens_cols].values.astype(np.float32))
    Cg = np.nan_to_num(df[cond_cols].values.astype(np.float32)) if cond_cols else None
    n = len(X); y = np.zeros(n, dtype=int); y[int(n*0.7):] = 1
    return {"series": (X, y, Cg)}, len(sens_cols), len(cond_cols), f"Zenodo {xl.sheet_names[idx]}"

def load_codlag():
    df = pd.read_csv("/root/autodl-tmp/data/real/CODLAG/UCI CBM Dataset/data.txt", sep=r"\s+", header=None)
    X = np.nan_to_num(df.values.astype(np.float32)); n = len(X)
    y = np.zeros(n, dtype=int); y[int(n*0.7):] = 1
    return {"series": (X, y, None)}, X.shape[1], 0, "CODLAG"

def load_hai(version):
    base = f"/root/autodl-tmp/data/HAI_LogHub/hai-{version}"
    sep = ";" if version=="20.07" else ","
    trdf = pd.concat([pd.read_csv(f, sep=sep, on_bad_lines="skip", low_memory=False) for f in sorted(glob.glob(f"{base}/train*.csv"))], ignore_index=True)
    tedf = pd.concat([pd.read_csv(f, sep=sep, on_bad_lines="skip", low_memory=False) for f in sorted(glob.glob(f"{base}/test*.csv"))], ignore_index=True)
    exclude = ["time","timestamp","date","label","attack","Attack","anomaly","P1","P2"]
    cols = [c for c in trdf.columns if c not in exclude and trdf[c].dtype in ["float64","int64","float32","int32"] and c in tedf.columns]
    lc = next((c for c in ["Attack","attack","label","Label"] if c in tedf.columns), None)
    _san = lambda s: pd.to_numeric(s.astype(str).str.replace(chr(0),"",regex=False).str.strip(), errors="coerce")
    Xtr = np.nan_to_num(trdf[cols].apply(_san).values.astype(np.float32))
    Xte = np.nan_to_num(tedf[cols].apply(_san).values.astype(np.float32))
    yte = (pd.to_numeric(tedf[lc], errors="coerce").fillna(0).values>0).astype(int) if lc else np.zeros(len(Xte), dtype=int)
    return {"train_0": (Xtr, np.zeros(len(Xtr),dtype=int), None), "test_0": (Xte, yte, None)}, len(cols), 0, f"HAI {version}"

LOADERS = {"fd001":lambda:load_fd(1),"fd002":lambda:load_fd(2),"fd003":lambda:load_fd(3),"fd004":lambda:load_fd(4),
           "skab":load_skab,"fdi":load_fdi,"uci525_noco":load_uci525_noco,"codlag":load_codlag,
           "zenodo_t1":lambda:load_zenodo(0),"zenodo_t2":lambda:load_zenodo(1),"zenodo_t3":lambda:load_zenodo(2),
           "hai_2204":lambda:load_hai("22.04"),"hai_2007":lambda:load_hai("20.07"),"hai_2103":lambda:load_hai("21.03")}
groups, n_feat, N_W, ds_name = LOADERS[args.dataset]()
N_S = min(n_feat, args.n_sensors)
HAS_COND = N_W > 0
USE_FILM = HAS_COND and (not args.no_film)
if not HAS_COND: N_W = 1  # 占位零工况
log(f"=== {ds_name} N_S={N_S} N_W={N_W} HAS_COND={HAS_COND} USE_FILM={USE_FILM} ===")

# ===== 构窗 (w, label, cond) =====
def build_windows(Xg, yg, Cg, label_mode="majority"):
    ws, ls, cs = [], [], []
    for t in range(W-1, len(Xg), STR):
        ws.append(Xg[t-W+1:t+1].T)
        ls.append(1 if yg[t-W+1:t+1].sum() > (W//2 if label_mode=="majority" else 0) else 0)
        cs.append(Cg[t-W+1:t+1].mean(0) if Cg is not None else np.zeros(N_W, dtype=np.float32))
    return ws, ls, cs
all_group_windows = {}
for gname, (Xg, yg, Cg) in groups.items():
    ws, ls, cs = build_windows(Xg, yg, Cg, "any" if args.dataset=="uci525_noco" else "majority")
    if len(ws) > 0: all_group_windows[gname] = (ws, ls, cs)

# ===== 不相交划分 (携带cond) =====
gnames = list(all_group_windows.keys())
def items_of(g): 
    ws,ls,cs = all_group_windows[g]; return list(zip(ws,ls,cs))
if args.dataset.startswith("fd0"):
    n_tr = int(len(gnames)*0.65); train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]; split_mode="engine_disjoint_65_35"
elif args.dataset.startswith("hai"):
    tr_items = items_of("train_0"); nv=int(len(tr_items)*0.15)
    tr_w, va_w = tr_items[:len(tr_items)-nv], tr_items[len(tr_items)-nv:]; te_w = items_of("test_0")
    split_mode="hai_official"; train_groups=test_groups=None
elif args.dataset == "skab":
    n_tr=int(len(gnames)*0.75); train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]; split_mode="file_disjoint_75_25"
elif args.dataset == "fdi":
    tr_items=[it for g in gnames if g.startswith("train_") for it in items_of(g) if it[1]==0]; nv=int(len(tr_items)*0.15)
    tr_w, va_w = tr_items[:len(tr_items)-nv], tr_items[len(tr_items)-nv:]
    te_w=[it for g in gnames if g.startswith("test_") for it in items_of(g)]; split_mode="engine_disjoint_official"; train_groups=test_groups=None
elif args.dataset == "uci525_noco":
    items=[it for g in gnames for it in items_of(g)]; n=len(items); i1,i2=int(n*0.60),int(n*0.75)
    tr_w=[it for it in items[:i1] if it[1]==0]; va_w=[it for it in items[i1:i2] if it[1]==0]; te_w=items[i2:]
    split_mode="temporal_60_15_25"; train_groups=test_groups=None
else:
    ws,ls,cs = all_group_windows["series"]; n=len(ws); i1,i2=int(n*0.55),int(n*0.65)
    tr_w=[(ws[i],ls[i],cs[i]) for i in range(i1) if ls[i]==0]; va_w=[(ws[i],ls[i],cs[i]) for i in range(i1,i2) if ls[i]==0]
    te_w=[(ws[i],ls[i],cs[i]) for i in range(i2,n)]; split_mode="temporal_55_10_35"; train_groups=test_groups=None
if train_groups is not None:
    tr_items=[it for g in train_groups for it in items_of(g) if it[1]==0]; nv=int(len(tr_items)*0.15)
    tr_w, va_w = tr_items[:len(tr_items)-nv], tr_items[len(tr_items)-nv:]
    te_w=[it for g in test_groups for it in items_of(g)]
if len(tr_w)>2500: tr_w=[tr_w[i] for i in np.random.RandomState(args.seed).choice(len(tr_w),2500,replace=False)]
if len(va_w)>1000: va_w=[va_w[i] for i in np.random.RandomState(args.seed+1).choice(len(va_w),1000,replace=False)]
log(f"Split {split_mode}: train={len(tr_w)} val={len(va_w)} test={len(te_w)} anom={sum(it[1] for it in te_w)}")
if len(tr_w)<5 or len(va_w)<2 or len(te_w)<5 or sum(it[1] for it in te_w)<2: log("ERROR insufficient"); sys.exit(1)

# ===== 传感器选择 + train_only 归一化 (含cond) =====
tr_arr = np.array([it[0] for it in tr_w])
if n_feat > N_S:
    keep = np.argsort(tr_arr.var(axis=(0,2)))[-N_S:]
else: keep = np.arange(n_feat)
sel = lambda w: w[keep]
tr_sel = np.array([sel(it[0]) for it in tr_w])
mx = tr_sel.mean(axis=(0,2)); sx = tr_sel.std(axis=(0,2))+1e-6
tr_cond = np.array([it[2] for it in tr_w]); mw = tr_cond.mean(0); sw = tr_cond.std(0)+1e-6
def tensors(items):
    return [(torch.tensor((sel(w)-mx[:,None])/sx[:,None], dtype=torch.float32),
             torch.tensor((c-mw)/sw, dtype=torch.float32)) for w,l,c in items]
train_t = tensors(tr_w); val_t = tensors(va_w); test_t = tensors(te_w)
test_labels = np.array([it[1] for it in te_w])

# ===== UnifiedHead (与主实验p0_ncm/p0_gt逐行一致) =====
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype), torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x
class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True, use_vae=True, concat=False):
        super().__init__()
        enc_dim = ns*dm; self.use_vae=use_vae; self.concat=concat
        in_dim = enc_dim + (cond_dim if concat else 0)
        self.to_mu=nn.Linear(in_dim,lat); self.to_logvar=nn.Linear(in_dim,lat)
        self.film=nn.Linear(cond_dim,lat*2); self.use_film=use_film
        self.from_latent=nn.Linear(lat,enc_dim); self.recon=nn.Linear(dm,win)
        self.ns=ns; self.dm=dm
    def forward(self, h, cond):
        B=h.shape[0]//self.ns
        pooled=h[:,:-2,:].mean(dim=1).reshape(B,self.ns,self.dm); flat=pooled.reshape(B,-1)
        if self.concat: flat=torch.cat([flat,cond],dim=-1)
        mu=self.to_mu(flat); lv=self.to_logvar(flat)
        if self.use_vae: z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        else: z=mu; lv=torch.zeros_like(lv)
        if self.use_film:
            g,b=self.film(cond).chunk(2,dim=-1); z=z*(1+g)+b
        h_dec=self.from_latent(z).reshape(B,self.ns,self.dm)
        return self.recon(h_dec), mu, lv

torch.manual_seed(args.seed); np.random.seed(args.seed)
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()
ctx0 = train_t[0][0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad():
    h0=pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape
head=UnifiedHead(N_S_a,D_M,W,LATENT,N_W,DROP,use_film=USE_FILM).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t)); pipe.model.train(); head.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; B=len(idx)
        ctxs=torch.stack([train_t[i][0] for i in idx]).cuda(); conds=torch.stack([train_t[i][1] for i in idx]).cuda()
        context=ctxs.reshape(B*N_S_a,W); gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        with torch.enable_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,mu,lv=head(h,conds)
            r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean(); loss=r+BETA*kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP); opt.step()
    sch.step()
    if (not torch.isfinite(loss)) or loss.item()>1e6: log(f"DIVERGED ep{ep+1}"); sys.exit(3)
    if (ep+1)%50==0: log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# ===== 评测 (max/mean聚合, 验证P99, paper5_full+双AUC) =====
pipe.model.eval(); head.eval()
def score_set(ts):
    out=[]; ch_out=[]
    with torch.no_grad():
        for bi in range(0,len(ts),32):
            batch=ts[bi:bi+32]; B=len(batch)
            ctxs=torch.stack([b[0] for b in batch]).cuda(); conds=torch.stack([b[1] for b in batch]).cuda()
            context=ctxs.reshape(B*N_S_a,W); gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds); sq=(ctxs-xh)**2
            if args.agg=="max": out.append(sq.mean(dim=2).max(dim=1)[0].cpu().numpy())
            else: out.append(sq.mean(dim=(1,2)).cpu().numpy())
            ch_out.append(sq.mean(dim=2).cpu().numpy())
    return np.nan_to_num(np.concatenate(out)), np.concatenate(ch_out)
vs, vs_ch = score_set(val_t); scores, scores_ch = score_set(test_t)
pr = average_precision_score(test_labels, scores); auc = roc_auc_score(test_labels, scores)
yl=np.zeros(len(test_labels),bool); _in=False; _st=0
for _i in range(len(test_labels)+1):
    if _i<len(test_labels) and test_labels[_i]==1:
        if not _in: _st=_i; _in=True
    else:
        if _in: _mid=_st+(_i-_st)//2; yl[_mid:_i]=True; _in=False
auc_late = roc_auc_score(yl, scores) if (yl.sum()>0 and (~yl).sum()>0) else 0.0
log(f"AUC_full={auc:.4f} AUC_late={auc_late:.4f}")
all_thr={}; primary=None
for pv in [80,85,90,93,95,97,99]:
    thr=np.percentile(vs,pv); pred=(scores>thr).astype(int)
    f1=f1_score(test_labels,pred,zero_division=0); prec=precision_score(test_labels,pred,zero_division=0)
    rec=recall_score(test_labels,pred,zero_division=0); fpr=float(np.mean(scores[test_labels==0]>thr)) if (test_labels==0).sum()>0 else 0
    s=(f1+pr+auc+prec+(1-fpr))/5; s_late=(f1+pr+auc_late+prec+(1-fpr))/5
    all_thr[f"P{pv}"]={"f1":round(float(f1),4),"precision":round(float(prec),4),"recall":round(float(rec),4),"fpr":round(fpr,4),"score":round(float(s),4),"paper5_full_late":round(float(s_late),4)}
    if pv==PRIMARY_PCT:
        primary={"f1":round(float(f1),4),"pr_auc":round(float(pr),4),"auc":round(float(auc),4),"auc_late":round(float(auc_late),4),
                 "precision":round(float(prec),4),"recall":round(float(rec),4),"fpr":round(fpr,4),"score":round(float(s),4),
                 "paper5_full_late":round(float(s_late),4),"agg":args.agg,"use_film":USE_FILM,"threshold":f"P{PRIMARY_PCT}(fixed)"}
    log(f"  P{pv}: F1={f1:.4f} FPR={fpr:.4f} full={s:.4f} late={s_late:.4f}")
tag=f"clean_{args.dataset}_W{W}_EP{EP}_full_s{args.seed}"
result={"dataset":args.dataset,"W":W,"EP":EP,"BS":BS,"n_sensors":N_S,"seed":args.seed,
        "protocol":{"split":split_mode,"normalization":"train_only","threshold_rule":f"fixed P{PRIMARY_PCT}","agg":args.agg,"use_film":USE_FILM,"framework":"UnifiedHead+FiLM+IdentityNorm"},
        "primary":primary,"threshold_free":{"pr_auc":round(float(pr),4),"auc":round(float(auc),4),"auc_late":round(float(auc_late),4)},
        "all_thresholds":all_thr,"time":round(time.time()-t0,1)}
json.dump(result, open(f"{OUT}/{tag}.json","w"), indent=2)
np.savez(f"{OUT}/{tag}_residuals.npz", scores=scores, scores_ch=scores_ch, y=test_labels, yl=yl)
log(f"PRIMARY P{PRIMARY_PCT}: full={primary['score']:.4f} late={primary['paper5_full_late']:.4f} film={USE_FILM}")
log("DONE")
