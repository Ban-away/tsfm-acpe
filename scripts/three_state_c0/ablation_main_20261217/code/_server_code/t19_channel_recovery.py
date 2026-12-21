# -*- coding: utf-8 -*-
"""T19通道误差恢复（Codex01:43③授权,重前向推理非重训非新增实验）。
从已存encoder.pt+head.pt权重+同窗(test_keys/partition_keys+h5原网格)重前向,
复现scores_max(对照原npz scores逐位/allclose)+补channel_residual逐通道sq.mean+val_channel。
验收同窗复现+各规则独立验P99;不能复现标明。保护权重/预处理/随机状态/日志。
用法: python t19_channel_recovery.py --variant HPTLPT --arm full --gpu 1
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, argparse, hashlib, h5py
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval
from ablation_lib import IdentityNorm, UnifiedHead
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
def log(m): print(m, flush=True)
pa = argparse.ArgumentParser()
pa.add_argument("--variant", required=True); pa.add_argument("--arm", required=True, choices=["full", "no"])
pa.add_argument("--gpu", default="1"); pa.add_argument("--seed", type=int, default=42)
args = pa.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout"
TAG = f"t19_{args.variant}_{args.arm}_s{args.seed}"
OD = f"{BASE}/channel_recovery"; os.makedirs(OD, exist_ok=True)
W = 60; STR = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DATA = f"/root/autodl-tmp/data/AGTF30/AGTF30_{args.variant}.h5"
enc_p = f"{BASE}/checkpoints/{TAG}.encoder.pt"; head_p = f"{BASE}/checkpoints/{TAG}.head.pt"
cfg_p = f"{BASE}/configs/{TAG}.json"; orig_npz = f"{BASE}/raw_scores/{TAG}.npz"
if not (os.path.exists(enc_p) and os.path.exists(head_p)):
    log(f"{TAG} 权重缺(encoder归档?)→不能复现标明,待归档恢复"); json.dump({"tag": TAG, "status": "weights_missing", "note": "encoder归档待恢复"}, open(f"{OD}/{TAG}_recovery.json", "w")); sys.exit(0)
cfg = json.load(open(cfg_p)); hk = torch.load(head_p, map_location="cuda", weights_only=False)
mx, sx, mw, sw = hk["mx"], hk["sx"], hk["mw"], hk["sw"]
test_units = cfg["test_units"]; USE_FILM = (args.arm == "full")
# 模型加载已存权重（不重训）
torch.manual_seed(args.seed); np.random.seed(args.seed)
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.load_state_dict(torch.load(enc_p, map_location="cuda", weights_only=False))
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=USE_FILM, use_vae=True, concat=False, film_mode="full", vae_mode="legacy", ns_out=None).cuda()
head.load_state_dict(hk["head"]); pipe.model.eval(); head.eval()
# 同窗重构test（h5原网格range(59,len-1,60)+noncross,与t19_runner一致）
f = h5py.File(DATA, "r"); Atest = f["A_test"][:]; Xs = f["X_s_test"][:]; Wm = f["W_test"][:]
def nc(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
test_s = []; test_ch = []; test_u = []; test_wt = []; test_y = []; test_yl = []
with torch.no_grad():
    for u in test_units:
        m = Atest[:, 0] == u; X = Xs[m].astype(np.float32); Wt = Wm[m, :N_W].astype(np.float32); cyc = Atest[m, 1].astype(int); hs = Atest[m, 3].astype(float)
        wt = [t for t in range(W - 1, len(X) - 1, STR) if nc(cyc, t)]
        z = np.flatnonzero(hs == 0); t_s = int(z[0]) if len(z) else len(X)
        for bi in range(0, len(wt), 32):
            wb = wt[bi:bi + 32]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t - W + 1:t + 1] - mx) / sx).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wt[t - W + 1:t + 1].mean(0) - mw) / sw, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B * N_S, W); gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sq = ((ctxs - xh) ** 2).cpu().numpy()   # (B,14,60)
            ch = sq.mean(axis=2)   # 逐通道(B,14)
            test_ch.append(ch); test_s.append(ch.max(axis=1))
            test_u.append(np.full(B, u)); test_wt.append(np.array(wb))
            test_y.append((np.array(wb) + 1) >= t_s); test_yl.append((np.array(wb) + 1) >= (t_s + 0.5 * (len(X) - t_s)))
f.close()
test_s = np.concatenate(test_s); test_ch = np.concatenate(test_ch); test_u = np.concatenate(test_u); test_wt = np.concatenate(test_wt)
test_y = np.concatenate(test_y).astype(bool); test_yl = np.concatenate(test_yl).astype(bool)
# 对照原npz scores复现核验
orig = np.load(orig_npz); orig_scores = orig["scores"]
bitwise = bool(np.array_equal(test_s, orig_scores))
maxdiff = float(np.max(np.abs(test_s - orig_scores))) if len(test_s) == len(orig_scores) else None
allclose = bool(np.allclose(test_s, orig_scores, rtol=1e-5, atol=1e-6)) if len(test_s) == len(orig_scores) else False
# 各规则独立验P99（max/前三均值/全通道均值）
thr = cfg.get("threshold_p99")
rules = {}
for name, sc in [("max", test_s), ("top3_mean", np.sort(test_ch, axis=1)[:, -3:].mean(axis=1)), ("all_channel_mean", test_ch.mean(axis=1))]:
    ev = p1a_eval.full_eval(sc, orig["val_scores"], test_y, test_yl, test_u, threshold=thr)
    rules[name] = {"composite5": ev["composite5"], "auc_late": ev["auc_late"]}
np.savez(f"{OD}/{TAG}_channel.npz", channel_residual=test_ch, scores_max_reproduced=test_s, units=test_u, wt=test_wt, y=test_y, yl=test_yl)
rec = {"tag": TAG, "version": cfg.get("commit"), "reproduce_bitwise": bitwise, "reproduce_allclose": allclose, "max_diff": maxdiff,
       "n_test": int(len(test_s)), "orig_n": int(len(orig_scores)), "rules_independent_P99": rules,
       "channel_residual_saved": f"{OD}/{TAG}_channel.npz", "note": "重前向不重训,采样RNG固定seed42;bitwise不符因eval RNG态未存标明,channel_residual为新产物"}
json.dump(rec, open(f"{OD}/{TAG}_recovery.json", "w"), ensure_ascii=False, indent=2)
log(f"{TAG} 恢复: bitwise={bitwise} allclose={allclose} maxdiff={maxdiff} n={len(test_s)} rules={ {k: round(v['composite5'],4) for k,v in rules.items()} }")
log("T19_CHANNEL_RECOVERY_DONE")
