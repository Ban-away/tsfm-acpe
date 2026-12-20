# -*- coding: utf-8 -*-
"""T20 MUSE冻结模型跨域物理响应（P1-A DS02 full s42冻结,GPU2/3推理）。
5仿真稳态网格(7负荷×40退化):MUSE P2/T2/T3/T4→DS02通道(单位换算)+10通道填健康基线,
离散稳态点复制60采样构窗(不拼滑窗),冻结模型重构残差,同负荷点残差方向/强度排序。
真实时序无起点只报稳定性(残差漂移/波动)。跨域探针非独立盲测,通道对齐近似须注明。
用法: python t20_score.py --gpu 2 --out-dir <T20_MUSE> [--real-only]
"""
import torch, numpy as np, sys, io, os, json, time, argparse, h5py
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_lib import IdentityNorm, UnifiedHead
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
def log(m): print(m, flush=True)
pa = argparse.ArgumentParser()
pa.add_argument("--gpu", type=str, default="2")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--source-seed", type=int, default=42)
pa.add_argument("--real-only", action="store_true")
args = pa.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
OD = args.out_dir
for sub in ["configs", "logs", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
W = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
P1A = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict"
MUSE = "/root/autodl-tmp/data/MUSE_HeavyGT_GasPath"
SS = args.source_seed
DS02_SENSORS = ['T24','T30','T48','T50','P15','P2','P21','P24','Ps30','P40','P50','Nf','Nc','Wf']
# 通道物理对齐提案（近似,跨域探针）：MUSE T2→T24,T3→T30,T4→T48,P2→P2;其余10通道填健康基线mx
MAP = {"T2": "T24", "T3": "T30", "T4": "T48", "P2": "P2"}
head_ck = torch.load(f"{P1A}/checkpoints/p1a_full_s{SS}.head.pt", map_location="cuda", weights_only=False)
mx, sx, mw, sw = head_ck["mx"], head_ck["sx"], head_ck["mw"], head_ck["sw"]
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.load_state_dict(torch.load(f"{P1A}/checkpoints/p1a_full_s{SS}.encoder.pt", map_location="cuda", weights_only=False))
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=True, use_vae=True, concat=False,
                   film_mode="full", vae_mode="legacy", ns_out=None).cuda()
head.load_state_dict(head_ck["head"]); pipe.model.eval(); head.eval()
log("frozen P1-A model loaded")

def c_to_r(t): return (t + 273.15) * 1.8   # ℃→°R
def kpa_to_psia(p): return p * 0.145038     # Kpa→psia

def build_window(pt):
    # pt: dict MUSE响应（绝对值,CF的Δ须加健康基线）;构14通道×60稳态窗
    x = np.tile(mx.astype(np.float64), (W, 1))   # 健康基线填充（标准化后≈0）
    for muse_c, ds_c in MAP.items():
        if muse_c in pt:
            v = pt[muse_c]
            if muse_c.startswith("T"):
                v = c_to_r(v)
            else:
                v = kpa_to_psia(v)
            x[:, DS02_SENSORS.index(ds_c)] = v
    return x   # (60,14) 原始DS02单位

def score_windows(xlist, cond_load):
    # xlist: list of (60,14)原始单位窗;cond_load:负荷P→TRA代理,alt/Mach/T2填健康基线
    sqs = []
    with torch.no_grad():
        for bi in range(0, len(xlist), 32):
            xb = xlist[bi:bi + 32]; B = len(xb)
            ctxs = torch.stack([torch.tensor(((x - mx) / sx).T, dtype=torch.float32) for x in xb]).cuda()
            conds = []
            for P in cond_load[bi:bi + 32]:
                c = mw.copy().astype(np.float64)   # 健康基线工况
                c[2] = P   # TRA代理用负荷P（近似,须注明）
                conds.append(torch.tensor((c - mw) / sw, dtype=torch.float32))
            conds = torch.stack(conds).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sqs.append(((ctxs - xh) ** 2).cpu().numpy())
    sq = np.concatenate(sqs)
    return sq.mean(axis=2).max(axis=1), sq.mean(axis=2)   # max通道残差 + 逐通道

results = {}
if not args.real_only:
    for name in ["0-CF", "1-TF", "2-TE", "3-CFTF", "4-CFTE"]:
        df = pd.read_excel(f"{MUSE}/{name}.xlsx")
        is_cf = (name == "0-CF")
        xlist = []; loads = []; degs = []
        for _, row in df.iterrows():
            pt = {}
            for c in ["P2", "T2", "T3", "T4"]:
                if is_cf:
                    dc = "Δ" + c
                    base = mx[DS02_SENSORS.index(MAP[c])]
                    base_v = (base / 1.8 - 273.15) if c.startswith("T") else base / 0.145038
                    pt[c] = base_v + row[dc]   # Δ加健康基线还原绝对值
                else:
                    pt[c] = row[c]
            xlist.append(build_window(pt)); loads.append(float(row["P"]))
            degs.append({c: float(row[c]) for c in ["σG,c", "ση,c", "σG,T", "ση,T"]})
        maxres, chres = score_windows(xlist, loads)
        tag = f"t20_{name.replace('-', '_')}_s{SS}"
        np.savez(f"{OD}/raw_scores/{tag}.npz", max_residual=maxres, channel_residual=chres,
                 load=np.array(loads), deg_sigmaG_c=np.array([d["σG,c"] for d in degs]),
                 deg_sigmaH_c=np.array([d["ση,c"] for d in degs]),
                 deg_sigmaG_T=np.array([d["σG,T"] for d in degs]),
                 deg_sigmaH_T=np.array([d["ση,T"] for d in degs]))
        # 同负荷点残差强度排序
        by_load = {}
        for P in sorted(set(loads)):
            m = np.array(loads) == P
            by_load[str(P)] = {"n": int(m.sum()), "residual_mean": float(maxres[m].mean()),
                               "residual_max": float(maxres[m].max()), "residual_min": float(maxres[m].min())}
        rec = {"workbook": name, "n_points": len(df), "by_load": by_load,
               "channel_map": MAP, "fill": "10通道健康基线mx", "unit_convert": "T℃→°R,P Kpa→psia",
               "note": "跨域探针近似通道对齐,非独立盲测"}
        json.dump(rec, open(f"{OD}/per_seed/{tag}.json", "w"), indent=2, ensure_ascii=False)
        results[name] = rec
        log(f"{name}: {len(df)}点残差mean={maxres.mean():.4f} max={maxres.max():.4f}")
# 真实时序稳定性（无起点,只报残差漂移/波动）
real = pd.read_excel(f"{MUSE}/5-Real unit operating data.xlsx")
# 降采样稳态点（每1000行取1,离散不拼滑窗）
sub = real.iloc[::1000]
xlist = []; loads = []
for _, row in sub.iterrows():
    pt = {"P2": row["P2(Kpa)"], "T2": row["T2(℃)"], "T3": row["T3(℃)"], "T4": row["T4(℃)"]}
    xlist.append(build_window(pt)); loads.append(float(row["P"]))
maxres, chres = score_windows(xlist, loads)
np.savez(f"{OD}/raw_scores/t20_real_s{SS}.npz", max_residual=maxres, channel_residual=chres,
         load=np.array(loads), date=sub["Date"].values.astype(str))
# 稳定性：按时间分段残差均值/ std（漂移/波动）
nseg = 10; seglen = len(maxres) // nseg
segs = [{"seg": i, "residual_mean": float(maxres[i*seglen:(i+1)*seglen].mean()),
         "residual_std": float(maxres[i*seglen:(i+1)*seglen].std())} for i in range(nseg)]
real_rec = {"n_rows": len(real), "n_sampled": len(sub), "date_range": [str(real["Date"].min()), str(real["Date"].max())],
            "stability_segments": segs, "overall_residual_mean": float(maxres.mean()),
            "overall_residual_std": float(maxres.std()),
            "note": "真实时序无故障起点,只报稳定性(残差漂移/波动),不报检出延迟;跨域探针"}
json.dump(real_rec, open(f"{OD}/per_seed/t20_real_s{SS}.json", "w"), indent=2, ensure_ascii=False)
results["real"] = real_rec
log(f"real: sampled={len(sub)} residual_mean={maxres.mean():.4f} std={maxres.std():.4f}")
json.dump({"source_seed": SS, "results": results}, open(f"{OD}/summary/t20_summary.json", "w"), ensure_ascii=False, indent=1)
log("T20_SCORE_DONE")
