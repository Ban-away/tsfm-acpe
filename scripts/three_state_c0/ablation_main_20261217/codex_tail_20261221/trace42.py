# -*- coding: utf-8 -*-
"""
P0缺口实验：freeze + random_init + Petrobras，全部用C0协议。
与chronos_universal_val.py代码级一致，只改模型加载方式。

3GPU分配（消融完成后启动）：
  GPU0: freeze       — Chronos-2冻结编码器(lr_enc=0)
  GPU1: random_init  — Chronos-2架构但随机权重
  GPU2: petrobras    — Chronos-2+C0在Petrobras数据上训练
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
import hashlib
from sklearn.metrics import roc_auc_score, average_precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datetime
from ablation_lib import (IdentityNorm, UnifiedHead, kl_divergence,
                          effective_kl_weight, standardize_window,
                          FILM_MODES, VAE_MODES, INPUT_NORMS, MOD_POSITIONS,
                          RepFiLM, OutputResidual, concat_condition_channels)
T_START = datetime.datetime.now().isoformat(timespec="seconds")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--tag", type=str, default="")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--exp", type=str, required=True,
                    choices=["freeze","freeze_train","random_init","finetune"])
parser.add_argument("--ep", type=int, default=300)
parser.add_argument("--train-windows", type=int, default=0)
parser.add_argument("--lr-enc", type=float, default=1e-3)
parser.add_argument("--lr-head", type=float, default=5e-3)
parser.add_argument("--head-clip", action="store_true")
parser.add_argument("--dataset", type=str, default="DS02")
parser.add_argument("--no-film", action="store_true")
parser.add_argument("--c-dim", type=int, default=4)
parser.add_argument("--no-vae", action="store_true")
parser.add_argument("--concat", action="store_true")
parser.add_argument("--film-mode", type=str, default="full", choices=list(FILM_MODES))
parser.add_argument("--vae-mode", type=str, default="legacy", choices=list(VAE_MODES))
parser.add_argument("--input-norm", type=str, default="global", choices=list(INPUT_NORMS))
parser.add_argument("--out-dir", type=str, default="")
parser.add_argument("--save-ckpt", type=str, default="head", choices=["none", "head", "full"])
parser.add_argument("--mod-position", type=str, default="latent", choices=list(MOD_POSITIONS))
parser.add_argument("--holdout", type=str, default="none", choices=["none", "interp", "extrap"])
parser.add_argument("--strict-stats", action="store_true")
parser.add_argument("--p1a", action="store_true")
parser.add_argument("--internal-in", action="store_true")
parser.add_argument("--official-split", action="store_true")
parser.add_argument("--noncross-flight", action="store_true")
args = parser.parse_args()
if args.no_film and args.film_mode != "full":
    parser.error("--no-film 不能与 --film-mode scale/shift 组合")
if args.no_vae and args.vae_mode != "legacy":
    parser.error("--no-vae(legacy口径) 不能与 --vae-mode 组合；严格臂请用 --vae-mode deterministic/sample_nokl")
if args.vae_mode in ("deterministic", "sample_nokl") and args.head_clip:
    parser.error("严格VAE臂要求 head_clip=false，不得加 --head-clip（消除历史混杂）")
if args.mod_position != "latent":
    if args.no_film or args.film_mode != "full" or args.concat or args.no_vae or args.vae_mode != "legacy":
        parser.error("G4位置臂要求full VAE+默认FiLM配置(位置臂内部关闭latent FiLM)；不得组合 --no-film/--film-mode/--concat/--no-vae/--vae-mode")
    if args.head_clip:
        parser.error("G4位置臂要求 head_clip=false（对齐主配置）")
    if args.input_norm != "global":
        parser.error("G4位置臂固定全局输入标准化（单因素=调制位置）")
if args.holdout != "none" and args.dataset != "DS02":
    parser.error("--holdout 仅支持 DS02（G6 固定划分）")
_N1_SUBSETS = {"DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"}
if args.strict_stats and (args.dataset not in _N1_SUBSETS or args.holdout != "none"):
    parser.error("--strict-stats 仅 N1 子集(DS01/02/03/04/05/06/07/08a/08c)且无 holdout（严格健康协议，float64逻辑数据集无关）")
if args.p1a:
    args.save_ckpt = "full"   # P1-A 强制全量权重(encoder+head)+标准化参数+阈值
if not args.tag:
    args.tag = f"{args.exp}_s{args.seed}"

RES = args.out_dir
RESULTS_FILE = f"{RES}/p0_unified_{args.tag}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"

# C0配置（与主线完全一致）
W=60; STR=60; EP=args.ep; BS=64; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=args.lr_enc; LR_HEAD=args.lr_head; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2
KL_WEIGHT = effective_kl_weight(args.vae_mode, BETA)
POS = args.mod_position
INPUT_CONCAT = (POS == "input-concat")
USE_LATENT_FILM = (POS == "latent") and (not args.no_film)
STRICT_STATS = args.strict_stats
NONCROSS = args.noncross_flight
INTERNAL_IN = args.internal_in

# ===== G6 未见工况固定划分（g6_splits.json，训练前固定，不得重新拟合）=====
HOLDOUT = args.holdout
G6_SPEC = G6_GROUP = G6_REG = None
if HOLDOUT != "none":
    G6_SPEC = json.load(open("/root/autodl-tmp/logs_results/g6_condition_audit/g6_splits.json"))
    G6_GROUP = "INTERP" if HOLDOUT == "interp" else "EXTRAP"
    G6_REG = G6_SPEC["groups"][G6_GROUP]["region"]

def in_region(alt, mach):
    if HOLDOUT == "interp":
        return (alt >= G6_REG["alt_lo"]) & (alt < G6_REG["alt_hi"]) & (mach >= G6_REG["mach_lo"]) & (mach < G6_REG["mach_hi"])
    if HOLDOUT == "extrap":
        return alt >= G6_REG["alt_lo"]
    return np.zeros(np.shape(alt), dtype=bool)

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

# ============================================================
# IdentityNorm / UnifiedHead 已提取至 ablation_lib.py（默认参数行为逐位一致）
# film_mode: full/scale/shift；vae_mode: legacy/full/deterministic/sample_nokl
# ============================================================

# ============================================================
# 数据加载（与主线完全一致）
# ============================================================
def load_data_split_ncmapss(W, STR, val_ratio=0.2):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"][:,:N_W],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        unit_windows=[]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                ww=Wm[t-W+1:t+1].mean(0)
                if HOLDOUT!="none" and bool(in_region(ww[0],ww[1])):
                    continue   # 留出区域健康窗剔除（固定划分）
                unit_windows.append((t,X[t-W+1:t+1],ww))
        n_val=max(1,int(len(unit_windows)*val_ratio))
        if NONCROSS:
            # 严格航班隔离：先冻结原train/val归属，再各自剔跨航班输入窗+wt+1越界/不同航班窗
            def _nc_ok(t):
                return cyc[t-W+1]==cyc[t] and t+1<len(cyc) and cyc[t+1]==cyc[t]
            val_windows.extend((xw,ww) for (t,xw,ww) in unit_windows[:n_val] if _nc_ok(t))
            train_windows_all.extend((xw,ww) for (t,xw,ww) in unit_windows[n_val:] if _nc_ok(t))
        else:
            val_windows.extend((xw,ww) for (t,xw,ww) in unit_windows[:n_val])
            train_windows_all.extend((xw,ww) for (t,xw,ww) in unit_windows[n_val:])
    if HOLDOUT!="none":
        axl=[];awl=[];n_excl=0
        for X,Wm in zip(all_X,all_W):
            rm=in_region(Wm[:,0],Wm[:,1])   # 行级工况属留出区域的行剔除
            n_excl+=int(rm.sum());axl.append(X[~rm]);awl.append(Wm[~rm])
        ax=np.concatenate(axl);aw=np.concatenate(awl)
        assert n_excl==G6_SPEC["normalization_row_counts"][G6_GROUP]["rows_excluded"], f"行剔除数不符: {n_excl}"
    else:
        ax=np.concatenate(all_X);aw=np.concatenate(all_W)
    STATS_META = None
    if STRICT_STATS:
        # P1-A：先划分再拟合，仅1715训练窗的102900原始采样点，float64累加，总体std+1e-6
        _tr = np.stack([xw for xw, _ in train_windows_all]).astype(np.float64)
        _tc = np.stack([ww for _, ww in train_windows_all]).astype(np.float64)
        mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
        mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
        STATS_META = {"n_train_windows": int(len(train_windows_all)),
                      "n_sample_points": int(_tr.shape[0] * _tr.shape[1]),
                      "accum_dtype": "float64", "std_definition": "population(ddof=0)+1e-6",
                      "sensor_reduce_axes": "(window,time)", "cond_reduce_axes": "(window,)",
                      "channel_order": list(adapter.var_names()[0]),
                      "cond_order": list(adapter.var_names()[1][:N_W]),
                      "stats_sha256": hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest(),
                      "fit_after_split": True, "same_transform_train_val_test": True}
        log(f"strict-stats: n_points={STATS_META['n_sample_points']} hash={STATS_META['stats_sha256'][:16]}")
    else:
        mx=ax.mean(0);sx=ax.std(0)+1e-6
        mw=aw.mean(0);sw=aw.std(0)+1e-6
    def _mk_ctx(xw, ww):
        s = torch.tensor(standardize_window(xw,args.input_norm,mx,sx).T,dtype=torch.float32)
        c = torch.tensor((ww-mw)/sw,dtype=torch.float32)
        if INPUT_CONCAT:
            s = concat_condition_channels(s, c, W)   # 14→18通道，工况窗内恒定
        return s, c
    train_tensors=[_mk_ctx(xw,ww) for xw,ww in train_windows_all]
    val_tensors=[_mk_ctx(xw,ww) for xw,ww in val_windows]
    test_data={}
    for u in TEST:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"][:,:N_W],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        if NONCROSS:
            wt=np.array([t for t in wt if cyc[t-W+1]==cyc[t] and t+1<len(cyc) and cyc[t+1]==cyc[t]])
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"ye":((wt+1)>=t_s)&((wt+1)<(t_s+0.5*(len(X)-t_s))),"wt":wt}
        if HOLDOUT!="none":
            test_data[u]["region"]=np.array([bool(in_region(Wm[t-W+1:t+1].mean(0)[0],Wm[t-W+1:t+1].mean(0)[1])) for t in wt])
    extra_info={"raw_train_cond":np.array([ww for _,ww in train_windows_all+val_windows]),
                "stats_meta":STATS_META}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data, extra_info

def compute_all_metrics(all_s, all_y, all_yl, thr):
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc),
            "TP":TP,"FP":FP,"FN":FN,"TN":TN}

score_types = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
    "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

# ============================================================
# N-CMAPSS DS02（与主线完全一致）
# ============================================================
DS_PATHS = {"DS02":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5","DS04":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5","DS07":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS07.h5","DS01":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5","DS03":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS03-012.h5","DS05":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS05.h5","DS06":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS06.h5","DS08a":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS08a-009.h5","DS08c":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS08c-008.h5"}
DS_PATH = DS_PATHS[args.dataset]
cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS_PATH,"data.dataset":args.dataset})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = args.c_dim
labels_df, _lbl_chk = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache_v2_p0a",
                                    dataset=args.dataset, window_len=W, stride=STR)
log(f"labels v2 official_check: {_lbl_chk}")
if getattr(args, "official_split", False):
    _us = adapter.all_units_in_file()
    tu = sorted(u for u, sp in _us if sp == "dev")
    TEST = sorted(u for u, sp in _us if sp == "test")
    log(f"official-split {args.dataset}: dev={tu} test={TEST}")
elif args.dataset == "DS02":
    tu = [2,5,10,16,18]; TEST = [11,14,15,20]
else:
    tu = [1,2,3,4,5,6]; TEST = [7,8,9,10]
EXP_NAME = f"{args.exp}_c0"
log(f"N-CMAPSS DS02: N_CH={N_CH}, N_W={N_W}, exp={args.exp}")

# 加载数据
train_tensors, val_tensors, mx, sx, mw, sw, test_data, extra_info = load_data_split_ncmapss(W, STR)
if HOLDOUT!="none":
    _g6e=G6_SPEC["groups"][G6_GROUP]
    assert len(train_tensors)+len(val_tensors)==_g6e["train_remaining"], "留出后窗数与固定划分不符"
    assert len(val_tensors)==sum(v["n_val"] for v in _g6e["per_unit"].values()), "验证窗数与固定划分不符"
    assert len(train_tensors)==sum(v["n_train"] for v in _g6e["per_unit"].values()), "训练窗数与固定划分不符"
    _nreg=sum(int(test_data[u]["region"].sum()) for u in TEST)
    assert _nreg==_g6e["test_region_total"], f"区域测试窗数不符: {_nreg}"
    log(f"G6 {G6_GROUP}: train={len(train_tensors)} val={len(val_tensors)} region_test={_nreg} (固定划分断言全过)")
if args.train_windows > 0 and args.train_windows < len(train_tensors):
    _idx = np.random.RandomState(args.seed).permutation(len(train_tensors))[:args.train_windows]
    train_tensors = [train_tensors[i] for i in _idx]
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")
N_S = N_CH

# ============================================================
# 种子 + 模型加载
# ============================================================
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
RNG_STATE = {"torch": torch.get_rng_state().tolist(),
             "numpy": np.random.get_state()[1].tolist(),
             "python": list(random.getstate()[1])}

pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# InstanceNorm移除（与主线完全一致）；--internal-in 保留编码器内部实例归一化（P1-B入口对照）
if INTERNAL_IN:
    log("InstanceNorm保留（--internal-in，P1-B入口归一化对照）")
else:
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.')
            parent = pipe.model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    log("InstanceNorm已移除")

# ===== 根据实验类型修改模型 =====
if args.exp in ("freeze", "freeze_train"):
    # 冻结编码器：不传encoder参数给optimizer
    for p in pipe.model.parameters():
        p.requires_grad = False
    if args.exp == "freeze":
        pipe.model.eval()  # eval模式：dropout关闭（标准迁移学习）
        log("编码器已冻结 + eval模式（dropout关闭）")
    else:
        pipe.model.train()  # train模式：dropout激活（控制变量对比）
        log("编码器已冻结 + train模式（dropout激活，控制变量）")
    LR_ENC_ACTUAL = 0
elif args.exp == "random_init":
    # 随机初始化：重新初始化所有权重
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif type(m).__name__ == "Chronos2LayerNorm":
            nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
    pipe.model.apply(init_weights)
    log("模型权重已随机初始化（Xavier）")
    LR_ENC_ACTUAL = LR_ENC
else:
    LR_ENC_ACTUAL = LR_ENC

pipe.model.train() if args.exp not in ("freeze",) else None
# freeze_train保持train模式，freeze保持eval模式

# 测试encode获取维度
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(standardize_window(ud0["X"][:W],args.input_norm,mx,sx).T, dtype=torch.float32).cuda()
if INPUT_CONCAT:
    c0 = torch.tensor((ud0["W"][:W,:N_W].mean(0)-mw)/sw, dtype=torch.float32).cuda()
    ctx0 = concat_condition_channels(ctx0, c0, W)
gid0 = torch.zeros(ctx0.shape[0], dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape
log(f"encode成功: N_S={N_S_actual}, D_M={D_M}")

# 构建Head
head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP, use_film=USE_LATENT_FILM, use_vae=(not args.no_vae), concat=args.concat, film_mode=args.film_mode, vae_mode=args.vae_mode, ns_out=(N_CH if INPUT_CONCAT else None)).cuda()
FILM_PARAMS = head.film_param_count()
HEAD_PARAMS = sum(p.numel() for p in head.parameters())
# G4 位置模块（latent 臂为 None，legacy 路径不变）
rep_film = RepFiLM(N_W, D_M).cuda() if POS == "repr-film" else None
out_res = OutputResidual(N_W, N_S_actual, W).cuda() if POS == "output-residual" else None
EXTRA_PARAMS = (rep_film.param_count() if rep_film is not None else 0) + (out_res.param_count() if out_res is not None else 0)
log(f"head参数量={HEAD_PARAMS} film支路参数量={FILM_PARAMS} film_mode={args.film_mode} vae_mode={args.vae_mode} kl_weight={KL_WEIGHT} input_norm={args.input_norm} mod_position={POS} extra_params={EXTRA_PARAMS}")

# 优化器
head_params = list(head.parameters())
if rep_film is not None: head_params += list(rep_film.parameters())
if out_res is not None: head_params += list(out_res.parameters())
if args.exp == "freeze":
    # 只优化head
    opt = torch.optim.AdamW(head_params, lr=LR_HEAD, weight_decay=WD)
else:
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC_ACTUAL},
                             {"params": head_params, "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# ============================================================
# 训练（与主线完全一致）
# ============================================================
t0 = time.time()
loss_curve = []; kl_curve = []

def probe(stage, vals):
    with torch.no_grad():
        keys=list(vals)
        absmax=torch.stack([v.detach().abs().amax().float() for v in vals.values()]).cpu().tolist()
        row={'epoch':ep+1,'batch':bi//BS+1,'stage':stage,'absmax':dict(zip(keys,absmax))}
        if not all(np.isfinite(absmax)):
            row['window_indices']=idx.tolist()
            row['bad']=[k for k,x in zip(keys,absmax) if not np.isfinite(x)]
        with open(args.out_dir+'/batches.jsonl','a') as f:f.write(json.dumps(row)+chr(10))
        if 'bad' in row:
            log(str(row));sys.exit(3)

for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    if args.exp not in ("freeze",):
        pipe.model.train()
    head.train()
    if rep_film is not None: rep_film.train()
    if out_res is not None: out_res.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        tgt = ctxs[:, :N_CH, :] if INPUT_CONCAT else ctxs   # 重构目标始终为14传感通道
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            if rep_film is not None: h = rep_film(h, conds, N_S_actual)
            xh, mu, lv = head(h, conds)
            if out_res is not None: xh = out_res(xh, conds)
            if LOSS_TYPE == "mae":
                r = nn.functional.l1_loss(xh, tgt, reduction='none').sum(dim=(1,2)).mean()
            elif LOSS_TYPE == "huber":
                r = nn.functional.smooth_l1_loss(xh, tgt, reduction='none').sum(dim=(1,2)).mean()
            else:
                r = nn.functional.mse_loss(xh, tgt, reduction='none').sum(dim=(1,2)).mean()
            kl = kl_divergence(mu, lv)
            if KL_WEIGHT > 0:
                loss = r + KL_WEIGHT*kl
            else:
                loss = r  # 严格臂：KL 不参与损失（不连入计算图）
            probe('forward',dict(x=ctxs,cond=conds,h=h,mu=mu,lv=lv,exp_lv=lv.exp(),xh=xh,recon=r,kl=kl,loss=loss))
            opt.zero_grad(); loss.backward()
            probe('backward',{pfx+k:p.grad for pfx,m in [('head.',head),('encoder.',pipe.model)] for k,p in m.named_parameters() if p.grad is not None})
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            if args.head_clip:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            opt.step()
            probe('updated',{pfx+k:p for pfx,m in [('head.',head),('encoder.',pipe.model)] for k,p in m.named_parameters()})
    sch.step()
    if ep==68:
        log('No nonfinite value reproduced through epoch 69');sys.exit(0)
    loss_curve.append(float(loss.item())); kl_curve.append(float(kl.item()))
    if (not torch.isfinite(loss)) or loss.item() > 1e6:
        log(f"DIVERGED at ep {ep+1}: loss={loss.item()}")
        with open(RESULTS_FILE + ".diverged", "w") as f:
            f.write(f"seed={args.seed} ep={ep+1} loss={loss.item()}\n")
        if args.out_dir:
            os.makedirs(os.path.join(args.out_dir, "per_seed"), exist_ok=True)
            os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)
            with open(os.path.join(args.out_dir, "per_seed", f"{args.tag}.FAILED.json"), "w") as f:
                json.dump({"arm": args.tag, "seed": args.seed, "converged": False,
                           "status": "diverged", "diverged_epoch": ep+1,
                           "final_loss": float(loss.item()), "loss_curve": loss_curve,
                           "kl_curve": kl_curve, "args": vars(args)}, f, indent=2, default=str)
        sys.exit(3)
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
TRAIN_SECONDS = time.time() - t0

# ============================================================
# 评测（与主线完全一致）
# ============================================================
pipe.model.eval()  # 所有实验评测时都用eval模式
head.eval()
if rep_film is not None: rep_film.eval()
if out_res is not None: out_res.eval()
log("开始评测...")
t_eval0 = time.time()

# 验证集
val_sq_list = []
val_mu_list = []; val_lv_list = []; val_cond_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        tgt = ctxs[:, :N_CH, :] if INPUT_CONCAT else ctxs
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        if rep_film is not None: h = rep_film(h, conds, N_S_actual)
        xh, _mu, _lv = head(h, conds)
        if out_res is not None: xh = out_res(xh, conds)
        sq = (tgt - xh)**2
        val_sq_list.append(sq.cpu().numpy())
        val_mu_list.append(_mu.cpu().numpy()); val_lv_list.append(_lv.cpu().numpy())
        val_cond_list.append(conds.cpu().numpy())
val_sq = np.concatenate(val_sq_list)
_val_mu = np.concatenate(val_mu_list); _val_lv = np.concatenate(val_lv_list)
_val_cond = np.concatenate(val_cond_list)
POSTERIOR = {"mu_mean": float(_val_mu.mean()), "mu_std": float(_val_mu.std()),
             "logvar_mean": float(_val_lv.mean()), "logvar_std": float(_val_lv.std()),
             "post_sigma_mean": float(np.exp(0.5*_val_lv).mean()),
             "kl_final_val": float(-0.5*(1+_val_lv-_val_mu**2-np.exp(_val_lv)).sum(axis=1).mean())}
with torch.no_grad():
    _vc = torch.tensor(_val_cond, dtype=torch.float32).cuda()
    if POS == "repr-film":
        _fr = rep_film.film(_vc).cpu().numpy()
        _g, _b = _fr[:, :D_M], _fr[:, D_M:]
        FILM_RESPONSE = {"position": POS, "gamma_mean": float(_g.mean()), "gamma_std": float(_g.std()),
                         "delta_mean": float(_b.mean()), "delta_std": float(_b.std())}
    elif POS == "output-residual":
        _r = out_res.res(_vc).cpu().numpy()
        FILM_RESPONSE = {"position": POS, "res_mean": float(_r.mean()), "res_std": float(_r.std()),
                         "note": "残差作用于标准化输出空间(非反标准化量测)"}
    elif POS == "input-concat":
        FILM_RESPONSE = {"position": POS, "note": "latent film未使用;工况经输入通道进入(14→18)"}
    else:
        _fr = head.film(_vc).cpu().numpy()
        if args.film_mode == "full":
            _g, _b = _fr[:, :LATENT], _fr[:, LATENT:]
            FILM_RESPONSE = {"gamma_mean": float(_g.mean()), "gamma_std": float(_g.std()),
                             "delta_mean": float(_b.mean()), "delta_std": float(_b.std())}
        elif args.film_mode == "scale":
            FILM_RESPONSE = {"gamma_mean": float(_fr.mean()), "gamma_std": float(_fr.std())}
        else:
            FILM_RESPONSE = {"delta_mean": float(_fr.mean()), "delta_std": float(_fr.std())}

# 测试集
test_sq_dict = {}; all_y = []; all_yl = []; all_ye = []
for u in TEST:
    td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]
    sc_list = []
    for bi in range(0, len(wt), 32):
        wb = wt[bi:bi+32]; B = len(wb)
        ctxs = torch.stack([torch.tensor(standardize_window(X[t-W+1:t+1],args.input_norm,mx,sx).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
        tgt = ctxs
        if INPUT_CONCAT:
            ctxs = torch.stack([concat_condition_channels(ctxs[i], conds[i], W) for i in range(B)])
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            if rep_film is not None: h = rep_film(h, conds, N_S_actual)
            xh, _, _ = head(h, conds)
            if out_res is not None: xh = out_res(xh, conds)
            sq = (tgt - xh)**2
            sc_list.append(sq.cpu().numpy())
    test_sq_dict[u] = np.concatenate(sc_list)[:len(wt)]
    all_y.extend(td["y"]); all_yl.extend(td["yl"]); all_ye.extend(td["ye"])
all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool); all_ye = np.asarray(all_ye, dtype=bool)
EVAL_SECONDS = time.time() - t_eval0

# 评分（与主线完全一致：4分数×6阈值=24组合）
best_composite = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
best_composite_5 = -1; best_combo_5 = ""; best_metrics_5 = {}
for sname, sfn in score_types.items():
    val_scores = sfn(val_sq)
    test_scores = {u: sfn(test_sq_dict[u]) for u in TEST}
    all_s = np.concatenate([test_scores[u] for u in TEST])
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    _ehm = all_ye | (~all_y)
    auc_e = roc_auc_score(all_ye[_ehm], all_s[_ehm]) if len(np.unique(all_ye[_ehm])) > 1 else 0
    for pv in threshold_pcts:
        thr = np.percentile(val_scores, pv)
        m = compute_all_metrics(all_s, all_y, all_yl, thr)
        m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
        m["auc_early"] = float(auc_e); m["pr_auc_early"] = float(average_precision_score(all_ye[_ehm], all_s[_ehm])) if len(np.unique(all_ye[_ehm]))>1 else 0.0
        m["pr_auc"] = float(average_precision_score(all_yl, all_s)) if len(np.unique(all_yl))>1 else 0.0
        m["pr_auc_full"] = float(average_precision_score(all_y, all_s)) if len(np.unique(all_y))>1 else 0.0
        m["score"] = sname; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
        combo = f"{sname}_P{pv}"; all_score_results[combo] = m
        composite_8 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8
        m["composite_8"] = float(composite_8)
        if composite_8 > best_composite:
            best_composite = composite_8; best_combo = combo; best_metrics = m.copy()
        composite_5 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        m["composite_5"] = float(composite_5)
        m["paper5"] = float((m["f1"]+m["pr_auc"]+m["auc_late"]+m["prec"]+(1-m["fpr"]))/5)
        m["paper5_full"] = float((m["f1"]+m["pr_auc_full"]+m["auc_late"]+m["prec"]+(1-m["fpr"]))/5)
        if sname == "max" and composite_5 > best_composite_5:
            best_composite_5 = composite_5; best_combo_5 = combo; best_metrics_5 = m.copy()

# ===== G6 区域子集评测（主指标=留出区域测试窗子集）+ 逐机组breakdown + 调制探针网格 =====
all_score_results_region = {}; per_unit_region = {}; PROBE_GRID = None
if HOLDOUT != "none":
    _reg_by_u = {u: test_data[u]["region"] for u in TEST}
    _reg_mask = np.concatenate([_reg_by_u[u] for u in TEST])
    for sname, sfn in score_types.items():
        val_scores = sfn(val_sq)
        _tsr = {u: sfn(test_sq_dict[u])[_reg_by_u[u]] for u in TEST}
        all_s = np.concatenate([_tsr[u] for u in TEST])
        y_r = all_y[_reg_mask]; yl_r = all_yl[_reg_mask]; ye_r = all_ye[_reg_mask]
        auc_l = roc_auc_score(yl_r, all_s) if len(np.unique(yl_r)) > 1 else 0
        auc_f = roc_auc_score(y_r, all_s) if len(np.unique(y_r)) > 1 else 0
        _ehm = ye_r | (~y_r)
        auc_e = roc_auc_score(ye_r[_ehm], all_s[_ehm]) if len(np.unique(ye_r[_ehm])) > 1 else 0
        for pv in threshold_pcts:
            thr = np.percentile(val_scores, pv)
            m = compute_all_metrics(all_s, y_r, yl_r, thr)
            m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f); m["auc_early"] = float(auc_e)
            m["pr_auc_early"] = float(average_precision_score(ye_r[_ehm], all_s[_ehm])) if len(np.unique(ye_r[_ehm])) > 1 else 0.0
            m["pr_auc"] = float(average_precision_score(yl_r, all_s)) if len(np.unique(yl_r)) > 1 else 0.0
            m["pr_auc_full"] = float(average_precision_score(y_r, all_s)) if len(np.unique(y_r)) > 1 else 0.0
            m["score"] = sname; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
            m["paper5"] = float((m["f1"] + m["pr_auc"] + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5)
            m["paper5_full"] = float((m["f1"] + m["pr_auc_full"] + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5)
            all_score_results_region[f"{sname}_P{pv}"] = m
    _thr99 = np.percentile(score_types["max"](val_sq), 99)
    for u in TEST:
        _su = score_types["max"](test_sq_dict[u]); _ru = _reg_by_u[u]
        if int(_ru.sum()) == 0:
            per_unit_region[u] = {"n": 0}; continue
        _mu = compute_all_metrics(_su[_ru], test_data[u]["y"][_ru], test_data[u]["yl"][_ru], _thr99)
        _mu["auc_late"] = float(roc_auc_score(test_data[u]["yl"][_ru], _su[_ru])) if len(np.unique(test_data[u]["yl"][_ru])) > 1 else 0.0
        _mu["n"] = int(_ru.sum())
        per_unit_region[u] = _mu
    if USE_LATENT_FILM:
        _rawc = extra_info["raw_train_cond"]
        _tra_med = float(np.median(_rawc[:, 2])); _t2_med = float(np.median(_rawc[:, 3]))
        PROBE_GRID = []
        with torch.no_grad():
            for _alt in np.arange(10000, 35001, 1000):
                for _mach in np.arange(0.30, 0.7501, 0.05):
                    _c = (np.array([_alt, _mach, _tra_med, _t2_med]) - mw) / sw
                    _fr = head.film(torch.tensor(_c, dtype=torch.float32).unsqueeze(0).cuda()).cpu().numpy()[0]
                    _cell = {"alt": float(_alt), "mach": round(float(_mach), 4)}
                    if args.film_mode == "full":
                        _cell["gamma_mean"] = float(_fr[:LATENT].mean()); _cell["delta_mean"] = float(_fr[LATENT:].mean())
                    elif args.film_mode == "scale":
                        _cell["gamma_mean"] = float(_fr.mean())
                    else:
                        _cell["delta_mean"] = float(_fr.mean())
                    PROBE_GRID.append(_cell)
    log(f"G6区域评测完成: region_n={int(_reg_mask.sum())} max_P99_paper5_full={all_score_results_region['max_P99']['paper5_full']:.4f}")

_max_s = np.concatenate([score_types["max"](test_sq_dict[u]) for u in TEST])
np.savez(RESULTS_FILE.replace(".json", ".npz"), scores=_max_s, y=all_y, ye=all_ye, yl=all_yl)

# ===== P1-A 共同评价（总方案§3.4）=====
P1A_EVAL = None
if args.p1a:
    import p1a_eval
    _units_arr = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in TEST])
    _val_max = score_types["max"](val_sq)
    P1A_EVAL = p1a_eval.full_eval(_max_s, _val_max, all_y, all_yl, _units_arr)
    log(f"P1A eval: composite5={P1A_EVAL['composite5']} thr={P1A_EVAL['threshold_p99']:.6f} "
        f"det1%={P1A_EVAL['detection_1pct_fpr']['detection_rate']} det5%={P1A_EVAL['detection_5pct_fpr']['detection_rate']}")

# 保存结果
result = {"exp": args.exp, "config": {"W":W,"STR":STR,"EP":EP,"BS":BS,"LATENT":LATENT,
          "BETA":BETA,"WD":WD,"LR_ENC":LR_ENC_ACTUAL,"LR_HEAD":LR_HEAD,
          "GRAD_CLIP":GRAD_CLIP,"LOSS_TYPE":LOSS_TYPE,"DROP":DROP,"seed":args.seed,
          "train_windows":len(train_tensors),"head_clip":bool(args.head_clip),"dataset":args.dataset,"use_film":(not args.no_film),"no_vae":args.no_vae,"concat":args.concat,
          "film_mode":args.film_mode,"vae_mode":args.vae_mode,"input_norm":args.input_norm,"kl_weight":KL_WEIGHT,"film_param_count":FILM_PARAMS,
          "mod_position":POS,"extra_param_count":EXTRA_PARAMS,"holdout":HOLDOUT},
          "final_loss": float(loss.item()),
          "best_score": best_combo, "best_composite": float(best_composite),
          "best_metrics": best_metrics,
          "best_score_5": best_combo_5, "best_composite_5": float(best_composite_5), "all_score_results": all_score_results,
          "best_metrics_5": best_metrics_5,
          "all_scores": all_score_results,
          "threshold_source": "validation_set",
          "n_test_pos": int(np.sum(all_y)), "n_test_neg": int(np.sum(~all_y))}

all_results = {}
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f:
        all_results = json.load(f)
all_results[EXP_NAME] = result

with open(RESULTS_FILE, "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# ============================================================
# 新协议输出（--out-dir）：configs/checkpoints/raw_scores/per_seed
# ============================================================
if args.out_dir:
    import subprocess
    od = args.out_dir
    for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
        os.makedirs(os.path.join(od, sub), exist_ok=True)
    run = args.tag
    try:
        commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    val_max = score_types["max"](val_sq)
    thr99 = float(np.percentile(val_max, 99))
    cfg_full = {"args": vars(args), "W": W, "STR": STR, "EP": EP, "BS": BS, "LATENT": LATENT,
                "BETA": BETA, "KL_WEIGHT": KL_WEIGHT, "WD": WD, "LR_ENC": LR_ENC_ACTUAL,
                "LR_HEAD": LR_HEAD, "GRAD_CLIP": GRAD_CLIP, "LOSS_TYPE": LOSS_TYPE, "DROP": DROP,
                "head_clip": bool(args.head_clip), "film_mode": args.film_mode,
                "vae_mode": args.vae_mode, "input_norm": args.input_norm,
                "film_param_count": FILM_PARAMS, "head_param_count": HEAD_PARAMS,
                "N_CH": N_CH, "N_S": N_S_actual, "D_M": D_M, "c_dim": N_W,
                "mod_position": POS, "extra_param_count": EXTRA_PARAMS,
                "ns_in": N_S_actual, "ns_out": head.ns_out, "eval_seconds": EVAL_SECONDS,
                "holdout": HOLDOUT,
                "g6_group": G6_GROUP, "g6_sha256": G6_SPEC["sha256"] if G6_SPEC else None,
                "g6_region": G6_REG,
                "strict_stats": extra_info.get("stats_meta"), "p1a": bool(args.p1a), "rng_state": RNG_STATE,
                "internal_in": INTERNAL_IN,
                "region_test_windows": int(sum(int(test_data[u]["region"].sum()) for u in TEST)) if HOLDOUT != "none" else None,
                "position_note": {"latent": "隐空间FiLM(主配置)",
                                   "input-concat": "工况拼接输入通道14→18,窗内恒定,通道无关接口;重构目标仍14传感通道",
                                   "repr-film": "编码器输出表征逐通道FiLM(dm维),沿token/series广播",
                                   "output-residual": "解码输出+工况残差R(c),作用于标准化输出空间"}[POS],
                "train_units": tu, "test_units": TEST,
                "train_windows": len(train_tensors), "val_windows": len(val_tensors),
                "test_windows": int(len(all_y)),
                "dataset": args.dataset, "data_path": DS_PATH, "model_path": MODEL,
                "commit": commit, "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0), "python": sys.version.split()[0],
                "start_time": T_START, "end_time": datetime.datetime.now().isoformat(timespec="seconds"),
                "train_seconds": TRAIN_SECONDS,
                "inference_samples": 1,
                "inference_note": "评测为单次重参数化采样(full VAE legacy)；阈值仅来自健康验证P99，测试ROC工作点不反用于部署阈值；统计以种子/机组为单位",
                "norm_note": "perwindow臂:逐窗统计量不恢复,评分在逐窗标准化空间;工况向量仍用训练集全局统计量" if args.input_norm == "perwindow" else "global:训练集全局统计量+IdentityNorm"}
    with open(f"{od}/configs/{run}.json", "w") as f:
        json.dump(cfg_full, f, indent=2, default=str)
    if args.save_ckpt in ("head", "full"):
        torch.save({"head": head.state_dict(), "ns": N_S_actual, "dm": D_M, "win": W,
                    "lat": LATENT, "cond_dim": N_W, "film_mode": args.film_mode,
                    "vae_mode": args.vae_mode, "use_film": (not args.no_film),
                    "concat": args.concat, "seed": args.seed, "commit": commit,
                    "mod_position": POS, "ns_out": head.ns_out,
                    "mx": mx, "sx": sx, "mw": mw, "sw": sw,
                    "rep_film": rep_film.state_dict() if rep_film is not None else None,
                    "out_res": out_res.state_dict() if out_res is not None else None},
                   f"{od}/checkpoints/{run}.head.pt")
    if args.save_ckpt == "full":
        torch.save(pipe.model.state_dict(), f"{od}/checkpoints/{run}.encoder.pt")
        log("警告: full编码器ckpt约477MB/run，注意磁盘")
    _units = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in TEST])
    _wt = np.concatenate([test_data[u]["wt"] for u in TEST])
    _sq_half = np.concatenate([np.stack([test_sq_dict[u][:, :, :W//2].mean(axis=2),
                                         test_sq_dict[u][:, :, W//2:].mean(axis=2)], axis=2) for u in TEST])
    _val_sq_half = np.stack([val_sq[:, :, :W//2].mean(axis=2), val_sq[:, :, W//2:].mean(axis=2)], axis=2)
    np.savez_compressed(f"{od}/raw_scores/{run}.npz",
                        scores=_max_s, y=all_y, ye=all_ye, yl=all_yl, units=_units, wt=_wt,
                        sq_half=_sq_half.astype(np.float32),
                        val_scores=val_max.astype(np.float32), val_sq_half=_val_sq_half.astype(np.float32),
                        **({"region": np.concatenate([test_data[u]["region"] for u in TEST])} if HOLDOUT != "none" else {}))
    _primary = all_score_results_region["max_P99"] if HOLDOUT != "none" else all_score_results["max_P99"]
    per_seed = {"arm": run, "seed": args.seed, "exp": args.exp,
                "primary_combo": "max_P99", "primary_metrics": _primary,
                "holdout": HOLDOUT, "g6_group": G6_GROUP,
                "full_test_metrics": all_score_results["max_P99"] if HOLDOUT != "none" else None,
                "per_unit_region": per_unit_region if HOLDOUT != "none" else None,
                "probe_grid": PROBE_GRID,
                "threshold_p99_value": thr99, "converged": True,
                "test_windows": int(len(all_y)),
                "train_seconds": TRAIN_SECONDS, "final_loss": float(loss.item()),
                "eval_seconds": EVAL_SECONDS, "mod_position": POS, "extra_param_count": EXTRA_PARAMS,
                "inference_samples": 1,
                "p1a_eval": P1A_EVAL, "strict_stats": extra_info.get("stats_meta"),
                "internal_in": INTERNAL_IN,
                "loss_curve": loss_curve, "kl_curve": kl_curve,
                "posterior_val": POSTERIOR, "film_response_val": FILM_RESPONSE,
                "film_param_count": FILM_PARAMS, "head_param_count": HEAD_PARAMS,
                "config_path": f"{od}/configs/{run}.json",
                "raw_score_path": f"{od}/raw_scores/{run}.npz",
                "checkpoint_path": f"{od}/checkpoints/{run}.head.pt" if args.save_ckpt != "none" else None,
                "legacy_json": RESULTS_FILE}
    with open(f"{od}/per_seed/{run}.json", "w") as f:
        json.dump(per_seed, f, indent=2, default=str)
    if P1A_EVAL is not None:
        with open(f"{od}/per_seed/{run}.p1a_eval.json", "w") as f:
            json.dump(P1A_EVAL, f, indent=2, default=str)
    log(f"新协议输出完成: {od} (thr_P99={thr99:.6f})")

del pipe, head; torch.cuda.empty_cache()

log(f"\n=> {EXP_NAME}:")
log(f"   8指标: {best_combo}(val) 综合={best_composite:.4f} "
    f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} "
    f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} "
    f"acc={best_metrics['acc']:.4f}")
log(f"   5指标: {best_combo_5}(val) 综合={best_composite_5:.4f} "
    f"F1={best_metrics_5['f1']:.4f} FPR={best_metrics_5['fpr']:.4f} "
    f"AUC_l={best_metrics_5['auc_late']:.4f}")
log(f"   TP={best_metrics['TP']} FP={best_metrics['FP']} FN={best_metrics['FN']} TN={best_metrics['TN']} "
    f"n_pos={int(np.sum(all_y))} n_neg={int(np.sum(~all_y))} ({time.time()-t0:.0f}s)")
log(f"DONE")
