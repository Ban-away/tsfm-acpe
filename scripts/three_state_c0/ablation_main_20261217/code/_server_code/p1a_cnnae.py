# -*- coding: utf-8 -*-
"""P1-A 同窗 DS02 CNN-AE（总方案§3.4）。
数据/划分/标签/统计量与 Chronos 两臂完全一致（v2 标签、1715/427 健康窗、strict-stats 仅训练窗 float64 总体 std）；
网络复用 cnn_ae_fair.py 定义（Conv1d 14→32→16 / 16→32→14，k3p1 ReLU）；
EP300/BS64/AdamW lr1e-3 wd1e-3/cosine，早停 patience30（427 健康验证 L1，每 10ep，恢复最优）；
评价 p1a_eval 共同模块；保存全量权重+标准化参数+阈值。
用法: python p1a_cnnae.py --seed 42 --gpu 2 --out-dir <P1A目录>
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, random, argparse, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

def log(m): print(m, flush=True)
pa = argparse.ArgumentParser()
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--gpu", type=str, default="2")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--tag", type=str, default="")
pa.add_argument("--noncross-flight", action="store_true")
pa.add_argument("--key-check-tag", type=str, default="nc_DS02_full_s42")
args = pa.parse_args()
NONCROSS = args.noncross_flight
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
TAG = args.tag or f"p1a_cnnae_s{args.seed}"
OD = args.out_dir
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
if os.path.exists(f"{OD}/per_seed/{TAG}.FAILED.json"):
    log(f"[{TAG}] FAILED终态已存在,非零退出"); sys.exit(1)
if os.path.exists(f"{OD}/per_seed/{TAG}.json"):
    log(f"[{TAG}] 收敛终态已存在,跳过"); sys.exit(0)
try:
    os.mkdir(f"{OD}/.lock_{TAG}")   # per-tag原子锁防重
except FileExistsError:
    log(f"[{TAG}] 锁存在(重入防护),退出"); sys.exit(0)
T_START = time.time()
W = 60; STR = 60; EP = 300; BS = 64; LR = 1e-3; WD = 1e-3; PATIENCE = 30

cfg_data = load_config(None, {"data.kind": "ncmapss",
                              "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5",
                              "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
labels_df, chk = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache_v2_p0a",
                               dataset="DS02", window_len=W, stride=STR)
assert chk.get("all_match"), chk
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]

train_windows_all = []; val_windows = []
for u in tu:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :4], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    uw = []
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            uw.append((t, X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)))
    nv = max(1, int(len(uw) * 0.2))
    if NONCROSS:
        def _nc_ok(t):
            return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
        val_windows.extend((xw, ww) for (t, xw, ww) in uw[:nv] if _nc_ok(t))
        train_windows_all.extend((xw, ww) for (t, xw, ww) in uw[nv:] if _nc_ok(t))
    else:
        val_windows.extend((xw, ww) for (t, xw, ww) in uw[:nv])
        train_windows_all.extend((xw, ww) for (t, xw, ww) in uw[nv:])
_exp_counts = (1710, 427) if NONCROSS else (1715, 427)
assert (len(train_windows_all), len(val_windows)) == _exp_counts, (len(train_windows_all), len(val_windows), _exp_counts)

# strict-stats：仅训练窗，float64，总体std+1e-6
_tr = np.stack([xw for xw, _ in train_windows_all]).astype(np.float64)
_tc = np.stack([ww for _, ww in train_windows_all]).astype(np.float64)
mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
STATS_META = {"n_train_windows": len(train_windows_all), "n_sample_points": int(_tr.shape[0] * _tr.shape[1]),
              "accum_dtype": "float64", "std_definition": "population(ddof=0)+1e-6",
              "sensor_reduce_axes": "(window,time)", "cond_reduce_axes": "(window,)",
              "channel_order": list(adapter.var_names()[0]), "cond_order": list(adapter.var_names()[1][:4]),
              "stats_sha256": hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest(),
              "fit_after_split": True, "same_transform_train_val_test": True}
log(f"strict-stats hash={STATS_META['stats_sha256'][:16]}")

def norm(xw):
    return torch.tensor(((xw - mx) / sx).T, dtype=torch.float32)   # (14,60)
train_t = torch.stack([norm(xw) for xw, _ in train_windows_all])
val_t = torch.stack([norm(xw) for xw, _ in val_windows])
test_data = {}
for u in TEST:
    ud = adapter.load_unit(u); X, Wm = ud["X"], ud["W"][:, :4]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    if NONCROSS:
        cyc = ud["cyc"]
        wt = np.array([t for t in wt if cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]])
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    test_data[u] = {"X": X, "wt": wt, "y": (wt + 1) >= t_s,
                    "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
test_t = {u: torch.stack([norm(test_data[u]["X"][t - W + 1:t + 1]) for t in test_data[u]["wt"]]) for u in TEST}
all_y = np.concatenate([test_data[u]["y"] for u in TEST])
all_yl = np.concatenate([test_data[u]["yl"] for u in TEST])
units_arr = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in TEST])

# 键一致性预检（与完整组键完全一致：train/val/test名单/窗数/通道/归一化哈希/版本,仅模型分支CNN-AE异）
KEY_CHECK = None
if NONCROSS and args.key_check_tag:
    kcfgp = f"{OD}/configs/{args.key_check_tag}.json"
    KEY_CHECK = {"key_check_tag": args.key_check_tag, "stats_sha256": STATS_META["stats_sha256"],
                 "train_units": tu, "test_units": TEST, "train_windows": len(train_windows_all),
                 "val_windows": len(val_windows), "test_windows": int(len(all_y)),
                 "channel_order": STATS_META["channel_order"]}
    if os.path.exists(kcfgp):
        kc = json.load(open(kcfgp)); mism = []
        if (kc.get("strict_stats") or {}).get("stats_sha256") != STATS_META["stats_sha256"]: mism.append("stats_sha256")
        if kc.get("train_units") != tu: mism.append("train_units")
        if kc.get("test_units") != TEST: mism.append("test_units")
        if kc.get("train_windows") != len(train_windows_all): mism.append("train_windows")
        if kc.get("val_windows") != len(val_windows): mism.append("val_windows")
        # test_windows以full组per_seed为权威（config可能未写test_windows=None）
        kpsp = f"{OD}/per_seed/{args.key_check_tag}.json"
        kc_test = json.load(open(kpsp)).get("test_windows") if os.path.exists(kpsp) else kc.get("test_windows")
        if kc_test != int(len(all_y)): mism.append("test_windows")
        KEY_CHECK["mismatch"] = mism; KEY_CHECK["ref_test_windows"] = kc_test
        if mism:
            log(f"KEY_CHECK_FAIL {mism}")
            json.dump({"tag": TAG, "status": "failed", "reason": "key_check_fail", "mismatch": mism,
                       "key_check": KEY_CHECK, "time": time.strftime("%F %T")},
                      open(f"{OD}/per_seed/{TAG}.FAILED.json", "w"))
            sys.exit(2)
        log(f"KEY_CHECK_PASS vs {args.key_check_tag}")
    else:
        KEY_CHECK["note"] = "full组config尚未产出,记录键待full产出后核"
        log("KEY_CHECK_PENDING full config absent")

class CNN_AE(nn.Module):
    def __init__(self, n_ch=14):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(n_ch, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 16, 3, padding=1), nn.ReLU())
        self.dec = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, n_ch, 3, padding=1))
    def forward(self, x):   # x (B,14,60)
        return self.dec(self.enc(x))

torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
RNG_STATE = {"torch": torch.get_rng_state().tolist(), "numpy": np.random.get_state()[1].tolist(),
             "python": list(random.getstate()[1])}
model = CNN_AE().cuda()
N_PARAMS = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

def val_loss():
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(val_t), BS):
            xb = val_t[i:i + BS].cuda(); xh = model(xb)
            tot += float(nn.functional.l1_loss(xh, xb).item()) * len(xb); n += len(xb)
    return tot / n

best_vl, best_state, bad = float("inf"), None, 0
loss_curve = []; t0 = time.time(); stop_ep = EP
for ep in range(EP):
    perm = np.random.permutation(len(train_t)); model.train(); el = 0.0
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi + BS]; xb = train_t[idx].cuda()
        xh = model(xb); loss = nn.functional.l1_loss(xh, xb)
        opt.zero_grad(); loss.backward(); opt.step()
        el += float(loss.item()) * len(idx)
    sch.step(); loss_curve.append(el / len(perm))
    if (ep + 1) % 10 == 0:
        vl = val_loss()
        if vl < best_vl:
            best_vl = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 10
            if bad >= PATIENCE:
                stop_ep = ep + 1; log(f"early stop @Ep{ep+1} best_val={best_vl:.4f}"); break
    if (ep + 1) % 50 == 0: log(f"Ep{ep+1} loss={loss_curve[-1]:.4f} ({time.time()-t0:.0f}s)")
if best_state is not None: model.load_state_dict(best_state)
TRAIN_SECONDS = time.time() - t0
model.eval()

def score_set(T):
    sqs = []
    with torch.no_grad():
        for i in range(0, len(T), 256):
            xb = T[i:i + 256].cuda(); xh = model(xb)
            sqs.append(((xb - xh) ** 2).cpu().numpy())
    sq = np.concatenate(sqs)
    return p1a_eval.scores_max(sq), sq.mean(axis=2)

val_scores, _ = score_set(val_t)
test_scores = {}; test_ch = {}
for u in TEST:
    s, ch = score_set(test_t[u]); test_scores[u] = s; test_ch[u] = ch
all_s = np.concatenate([test_scores[u] for u in TEST])
all_ch = np.concatenate([test_ch[u] for u in TEST])
EV = p1a_eval.full_eval(all_s, val_scores, all_y, all_yl, units_arr)
log(f"P1A CNN-AE s{args.seed}: composite5={EV['composite5']} thr={EV['threshold_p99']:.6f} ep={stop_ep}")

import subprocess
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
cfg = {"arm": "CNN-AE", "dataset": "DS02", "seed": args.seed, "W": W, "STR": STR, "EP": EP, "BS": BS,
       "LR": LR, "WD": WD, "PATIENCE": PATIENCE, "loss": "L1", "optimizer": "AdamW", "scheduler": "cosine",
       "architecture": "Conv1d 14->32->16 enc / 16->32->14 dec, k3 p1 ReLU (cnn_ae_fair)",
       "n_params": N_PARAMS, "early_stop_ep": stop_ep, "best_val_loss": best_vl,
       "strict_stats": STATS_META, "rng_state": RNG_STATE, "inference_samples": 1,
       "train_windows": len(train_windows_all), "val_windows": len(val_windows), "test_windows": int(len(all_y)),
       "train_units": tu, "test_units": TEST, "noncross_flight": NONCROSS, "key_check": KEY_CHECK,
       "label_version": "v2_hsrow_20261218", "commit": commit, "torch": torch.__version__,
       "gpu": torch.cuda.get_device_name(0), "start_time": T_START, "train_seconds": TRAIN_SECONDS,
       "threshold_p99": EV["threshold_p99"], "percentile_method": "linear"}
json.dump(cfg, open(f"{OD}/configs/{TAG}.json", "w"), indent=2, default=str)
torch.save({"model": model.state_dict(), "mx": mx, "sx": sx, "mw": mw, "sw": sw,
            "threshold_p99": EV["threshold_p99"], "seed": args.seed, "commit": commit},
           f"{OD}/checkpoints/{TAG}.pt")
np.savez(f"{OD}/raw_scores/{TAG}.npz", scores=all_s, scores_ch=all_ch, y=all_y, yl=all_yl,
         val_scores=val_scores, units=units_arr,
         wt=np.concatenate([test_data[u]["wt"] for u in TEST]))
per_seed = {"arm": TAG, "seed": args.seed, "method": "CNN-AE", "primary_combo": "max_P99",
            "composite5": EV["composite5"], "converged": True, "train_seconds": TRAIN_SECONDS,
            "early_stop_ep": stop_ep, "best_val_loss": best_vl, "loss_curve": loss_curve,
            "p1a_eval": EV, "strict_stats": STATS_META, "n_params": N_PARAMS,
            "config_path": f"{OD}/configs/{TAG}.json", "raw_score_path": f"{OD}/raw_scores/{TAG}.npz",
            "checkpoint_path": f"{OD}/checkpoints/{TAG}.pt"}
json.dump(per_seed, open(f"{OD}/per_seed/{TAG}.json", "w"), indent=2, default=str)
json.dump(EV, open(f"{OD}/per_seed/{TAG}.p1a_eval.json", "w"), indent=2, default=str)
# 清单条目（首轮固定清单隔离,fcntl锁）
import fcntl
meta = {"tag": TAG, "dataset": "DS02", "arm": "cnnae", "seed": args.seed, "version": commit,
        "config_hash": hashlib.sha256(open(f"{OD}/configs/{TAG}.json", "rb").read()).hexdigest(),
        "train_units": tu, "test_units": TEST,
        "partition_hash": hashlib.sha256(json.dumps([tu, TEST]).encode()).hexdigest(),
        "n_windows": int(len(all_y)), "status": "converged", "composite5": EV["composite5"],
        "noncross_flight": NONCROSS, "key_check": KEY_CHECK}
mp = f"{OD}/first42_expected.json"
with open(f"{OD}/.manifest.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    m = json.load(open(mp)) if os.path.exists(mp) else {"tags": [], "items": {}}
    if TAG not in m["tags"]:
        m["tags"].append(TAG)
    m["items"][TAG] = meta
    json.dump(m, open(mp, "w"), ensure_ascii=False, indent=1)
    fcntl.flock(lk, fcntl.LOCK_UN)
log("DONE")
