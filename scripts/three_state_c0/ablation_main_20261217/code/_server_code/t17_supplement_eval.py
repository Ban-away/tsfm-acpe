# -*- coding: utf-8 -*-
"""T17留出机补评（Codex15:34②授权方案,用原权重推理非重训,固定测试不改）。
grid用window_ends对齐Codex期望(14144/17134/15796/12691/14774)。
用fold原权重(leave{u}_full_s42,trained on 4 units exclude u)+原训练统计+原验证P99,
对留出机u独立取整轨迹(全窗含退化,noncross同航班,核真实hs起点)评分,原P99评价留出机退化检测。
用法: python t17_supplement_eval.py --fold-unit 2 --gpu 0
"""
import os, sys, io, json, argparse, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, "/root/autodl-tmp/code/scripts/three_state_c0")
import numpy as np, torch
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
from ablation_lib import IdentityNorm, UnifiedHead
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
import p1a_eval
pa = argparse.ArgumentParser()
pa.add_argument("--fold-unit", type=int, required=True, choices=[2, 5, 10, 16, 18])
pa.add_argument("--gpu", default="0"); pa.add_argument("--seed", type=int, default=42)
a = pa.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"; T17 = f"{BASE}/T17_loo"
OD = f"{T17}/supplement_eval"; os.makedirs(OD, exist_ok=True)
W = 60; STR = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
TAG = f"t17_loo_leave{a.fold_unit}_full_s{a.seed}"
# 独立tag锁防重 + 已终态跳过
_lock = f"{OD}/.lock_{TAG}"
try:
    os.mkdir(_lock)
except FileExistsError:
    print(f"{TAG} 锁存在(他卡在跑/已跑),跳过", flush=True); sys.exit(0)
if os.path.exists(f"{OD}/{TAG}_leaveout.npz"):
    print(f"{TAG} 补评npz已存,跳过", flush=True); sys.exit(0)
EXPECT = {2: 14144, 5: 17134, 10: 15796, 16: 12691, 18: 14774}
enc_p = f"{T17}/checkpoints/{TAG}.encoder.pt"; head_p = f"{T17}/checkpoints/{TAG}.head.pt"; cfg_p = f"{T17}/configs/{TAG}.json"
def log(m): print(m, flush=True)
if not (os.path.exists(enc_p) and os.path.exists(head_p)):
    log(f"{TAG} 权重缺,待归档"); json.dump({"tag": TAG, "status": "weights_missing"}, open(f"{OD}/{TAG}_supp.json", "w")); sys.exit(0)
cfg = json.load(open(cfg_p)); hk = torch.load(head_p, map_location="cuda", weights_only=False)
mx, sx, mw, sw = hk["mx"], hk["sx"], hk["mw"], hk["sw"]
_ps = f"{T17}/per_seed/{TAG}.json"
thr = json.load(open(_ps)).get("threshold_p99_value") if os.path.exists(_ps) else None   # 原验证P99在per_seed json
ad = get_adapter(load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"}))
ud = ad.load_unit(a.fold_unit); X, Wm, cyc = ud["X"], ud["W"][:, :N_W], ud["cyc"]
hs = ud.get("hs"); z = np.flatnonzero(hs == 0); t_s = int(z[0]) if len(z) else len(X)
def nc(t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if nc(t) and t >= W])   # window_ends+t>=W对齐Codex期望(p0_ncm测试grid t>=W)
grid_match = len(wt) == EXPECT[a.fold_unit]
log(f"{TAG} 留出机整轨迹窗={len(wt)} 期望{EXPECT[a.fold_unit]} grid_match={grid_match} hs起点={t_s}")
torch.manual_seed(a.seed); np.random.seed(a.seed)
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.load_state_dict(torch.load(enc_p, map_location="cuda", weights_only=False))
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=True, use_vae=True, concat=False, film_mode="full", vae_mode="legacy", ns_out=None).cuda()
head.load_state_dict(hk["head"]); pipe.model.eval(); head.eval()
scores = []; chs = []
with torch.no_grad():
    for bi in range(0, len(wt), 32):
        wb = wt[bi:bi + 32]; B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t - W + 1:t + 1] - mx) / sx).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t - W + 1:t + 1].mean(0) - mw) / sw, dtype=torch.float32) for t in wb]).cuda()
        context = ctxs.reshape(B * N_S, W); gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, _, _ = head(h, conds)
        sq = ((ctxs - xh) ** 2).cpu().numpy(); ch = sq.mean(axis=2)
        chs.append(ch); scores.append(ch.max(axis=1))
scores = np.concatenate(scores); chs = np.concatenate(chs)
y = (wt + 1) >= t_s; yl = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
units = np.full(len(wt), a.fold_unit)
# 用原验证P99评价留出机（固定测试分数不改,此为留出机独立补评）
_raw = f"{T17}/raw_scores/{TAG}.npz"
_val = np.load(_raw)["val_scores"] if os.path.exists(_raw) and "val_scores" in np.load(_raw) else None
ev = p1a_eval.full_eval(scores, _val, y, yl, units, threshold=thr) if thr is not None and _val is not None else {}
np.savez(f"{OD}/{TAG}_leaveout.npz", scores_max=scores, channel_residual=chs, units=units, wt=wt, y=y, yl=yl)
rec = {"tag": TAG, "leaveout_unit": a.fold_unit, "n_leaveout_windows": int(len(wt)), "expected": EXPECT[a.fold_unit],
       "grid_match": grid_match, "grid_func": "window_ends", "hs_onset": t_s, "threshold_p99_orig": thr,
       "leaveout_eval": {k: ev.get(k) for k in ("composite5", "auc_late", "auc_full") if k in ev},
       "note": "用fold原权重(4units exclude留出机)+原训练统计+原验证P99,留出机独立整轨迹补评,固定测试不改,非重训"}
json.dump(rec, open(f"{OD}/{TAG}_supp.json", "w"), ensure_ascii=False, indent=1)
log(f"{TAG} 补评完成 grid_match={grid_match} eval={rec['leaveout_eval']}")
log("T17_SUPPLEMENT_EVAL_DONE")
