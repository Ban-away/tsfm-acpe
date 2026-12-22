# -*- coding: utf-8 -*-
"""T34 CNN-AE泛化runner（复用DS02不跨航班CNN-AE结构训练协议,各自分区索引,严禁默认DS02）。
N-CMAPSS 8子集(--dataset DS01/03/04/05/06/07/08a/08c):official-split dev/test+noncross+cyc<3健康+strict-stats。
AGTF30 5变体(--variant HPTLPT/HPT/LPCHPC/HPC/ALL):T19 unit_holdout原分区索引(partition_keys train33/val9/test18)+hs健康。
CNN_AE Conv1d 14->32->16/16->32->14 k3p1 ReLU,300ep BS64 LR1e-3 AdamW cosine patience30,max_P99独立验证。
用法: python t34_cnnae.py --dataset DS01 --seed 42 --gpu 0 --out-dir T34_cnnae
      python t34_cnnae.py --variant HPTLPT --seed 42 --gpu 0 --out-dir T34_cnnae
"""
import os, sys, io
# CPU线程限制（import torch/numpy前设env,避免4进程各195线程抢60核致GPU负载低）
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import torch, torch.nn as nn, numpy as np, json, time, argparse, hashlib, random, subprocess, fcntl
torch.set_num_threads(1)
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
pa.add_argument("--dataset", type=str, default="")
pa.add_argument("--variant", type=str, default="")
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--gpu", default="0"); pa.add_argument("--out-dir", required=True); pa.add_argument("--tag", default="")
pa.add_argument("--key-check-tag", default="")
args = pa.parse_args()
assert bool(args.dataset) != bool(args.variant), "须--dataset(N-CMAPSS)或--variant(AGTF30)之一"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
OD = args.out_dir
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
SUB = args.dataset or args.variant
TAG = args.tag or f"t34_cnnae_{SUB}_s{args.seed}"
if os.path.exists(f"{OD}/per_seed/{TAG}.FAILED.json"):
    log(f"[{TAG}] FAILED终态已存在"); sys.exit(1)
if os.path.exists(f"{OD}/per_seed/{TAG}.json"):
    log(f"[{TAG}] 收敛终态已存在,跳过"); sys.exit(0)
try:
    os.mkdir(f"{OD}/.lock_{TAG}")
except FileExistsError:
    log(f"[{TAG}] 锁存在,退出"); sys.exit(0)
T_START = time.time(); W = 60; STR = 60; EP = 300; BS = 64; LR = 1e-3; WD = 1e-3; PATIENCE = 30
def nc_ok(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
train_windows_all = []; val_windows = []; test_data = {}; tu = []; TEST = []
if args.dataset:
    # N-CMAPSS子集official-split（显式各自data.path,严禁DS02默认,参照t22_frozen FILES）
    FILES = {"DS02": "N-CMAPSS_DS02-006.h5", "DS01": "N-CMAPSS_DS01-005.h5", "DS03": "N-CMAPSS_DS03-012.h5",
             "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5",
             "DS07": "N-CMAPSS_DS07.h5", "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
    DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
    cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": f"{DATA}/{FILES[args.dataset]}", "data.dataset": args.dataset})
    adapter = get_adapter(cfg_data)
    labels_df, chk = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache_v2_p0a", dataset=args.dataset, window_len=W, stride=STR)
    _us = adapter.all_units_in_file()
    tu = sorted(u for u, sp in _us if sp == "dev"); TEST = sorted(u for u, sp in _us if sp == "test")
    for u in tu:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :4], ud["cyc"]
        uw = [(t, X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)) for t in window_ends(X.shape[0], W, 1, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
        nv = max(1, int(len(uw) * 0.2))
        val_windows.extend((xw, ww) for (t, xw, ww) in uw[:nv] if nc_ok(cyc, t))
        train_windows_all.extend((xw, ww) for (t, xw, ww) in uw[nv:] if nc_ok(cyc, t))
    for u in TEST:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :4], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W and nc_ok(cyc, t)])
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        test_data[u] = {"X": X, "wt": wt, "y": (wt + 1) >= t_s, "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
    chan_order = list(adapter.var_names()[0]); cond_order = list(adapter.var_names()[1][:4])
else:
    # AGTF30变体T19 unit_holdout原分区索引（train/val用dev数组,test用test数组,按机组预分组避免每窗扫全数组）
    import h5py
    T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout"
    pk = np.load(f"{T19}/checkpoints/t19_{args.variant}_full_s42_partition_keys.npz", allow_pickle=True)
    tk = np.load(f"{T19}/checkpoints/t19_{args.variant}_full_s42_test_keys.npz", allow_pickle=True)
    DATA = f"/root/autodl-tmp/data/AGTF30/AGTF30_{args.variant}.h5"
    f = h5py.File(DATA, "r")
    Adev = f["A_dev"][:]; Xdev = f["X_s_dev"][:]; Wdev = f["W_dev"][:]
    Atest = f["A_test"][:]; Xtest = f["X_s_test"][:]; Wtest = f["W_test"][:]
    f.close()
    def pregroup(A, Xs, Wm):
        d = {}
        for u in np.unique(A[:, 0]):
            m = A[:, 0] == u
            # AGTF30 h5 X_s_dev/W_dev为float64,先astype float32再窗口均值float64统计（匹配t19_runner:137）
            d[int(u)] = {"X": Xs[m].astype(np.float32), "W": Wm[m, :4].astype(np.float32), "cyc": A[m, 1].astype(int), "hs": A[m, 3].astype(float)}
        return d
    dev_g = pregroup(Adev, Xdev, Wdev); test_g = pregroup(Atest, Xtest, Wtest)
    train_keys = pk["train_keys"]; val_keys = pk["val_keys"]; test_keys = tk["test_keys"]
    for (u, t) in train_keys:
        u, t = int(u), int(t); g = dev_g[u]; cyc = g["cyc"]
        if nc_ok(cyc, t): train_windows_all.append((g["X"][t - W + 1:t + 1], g["W"][t - W + 1:t + 1].mean(0)))
    for (u, t) in val_keys:
        u, t = int(u), int(t); g = dev_g[u]; cyc = g["cyc"]
        if nc_ok(cyc, t): val_windows.append((g["X"][t - W + 1:t + 1], g["W"][t - W + 1:t + 1].mean(0)))
    tu = sorted(set(int(u) for u, t in train_keys)); TEST = sorted(set(int(u) for u, t in test_keys))
    for u in TEST:
        g = test_g[u]; X = g["X"]; hs = g["hs"]
        z = np.flatnonzero(hs == 0); t_s = int(z[0]) if len(z) else len(X)
        wt = np.array([int(t) for (uu, t) in test_keys if int(uu) == u])
        test_data[u] = {"X": X, "wt": wt, "y": (wt + 1) >= t_s, "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
    chan_order = [f"S{i}" for i in range(14)]; cond_order = ["alt", "Mach", "TRA", "T2"]
# strict-stats仅训练窗float64总体std+1e-6
_tr = np.stack([xw for xw, _ in train_windows_all]).astype(np.float64)
_tc = np.stack([ww for _, ww in train_windows_all]).astype(np.float64)
mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
STATS_META = {"n_train_windows": len(train_windows_all), "n_sample_points": int(_tr.shape[0] * _tr.shape[1]),
              "accum_dtype": "float64", "std_definition": "population(ddof=0)+1e-6",
              "channel_order": chan_order, "cond_order": cond_order,
              "stats_sha256": hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest(),
              "fit_after_split": True, "same_transform_train_val_test": True}
log(f"{SUB} train={len(train_windows_all)} val={len(val_windows)} test={sum(len(test_data[u]['wt']) for u in TEST)} stats={STATS_META['stats_sha256'][:16]}")
def norm(xw): return torch.tensor(((xw - mx) / sx).T, dtype=torch.float32)
train_t = torch.stack([norm(xw) for xw, _ in train_windows_all])
val_t = torch.stack([norm(xw) for xw, _ in val_windows])
test_t = {u: torch.stack([norm(test_data[u]["X"][t - W + 1:t + 1]) for t in test_data[u]["wt"]]) for u in TEST}
all_y = np.concatenate([test_data[u]["y"] for u in TEST]); all_yl = np.concatenate([test_data[u]["yl"] for u in TEST])
units_arr = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in TEST])
# 训练前断言与相应full42一致（train/val计数+strict stats哈希+units/wt/y/yl,断言失败停该项不发车）
import glob
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
if args.dataset:
    cands = glob.glob(f"{BASE}/T21_noncross_round*/configs/nc_{args.dataset}_full_s42.json")
    full_npz = glob.glob(f"{BASE}/T21_noncross_round*/raw_scores/nc_{args.dataset}_full_s42.npz")
else:
    cands = [f"{BASE}/T19_unit_holdout/configs/t19_{args.variant}_full_s42.json"]
    full_npz = [f"{BASE}/T19_unit_holdout/raw_scores/t19_{args.variant}_full_s42.npz"]
fc = next((c for c in cands if os.path.exists(c)), None)
if fc:
    fcfg = json.load(open(fc)); fstats = fcfg.get("strict_stats") or {}
    mism = []
    if fstats.get("stats_sha256") and fstats["stats_sha256"] != STATS_META["stats_sha256"]: mism.append("stats_sha256")
    if fcfg.get("train_windows") is not None and fcfg["train_windows"] != len(train_windows_all): mism.append(f"train_windows{len(train_windows_all)}vs{fcfg['train_windows']}")
    if fcfg.get("val_windows") is not None and fcfg["val_windows"] != len(val_windows): mism.append(f"val_windows{len(val_windows)}vs{fcfg['val_windows']}")
    if fcfg.get("train_units") and sorted(fcfg["train_units"]) != sorted(tu): mism.append("train_units")
    if fcfg.get("test_units") and sorted(fcfg["test_units"]) != sorted(TEST): mism.append("test_units")
    if fcfg.get("test_windows") is not None and fcfg["test_windows"] != int(len(all_y)): mism.append(f"test_windows{len(all_y)}vs{fcfg['test_windows']}")
    fnpz = next((n for n in full_npz if os.path.exists(n)), None)
    if fnpz:
        fz = np.load(fnpz)
        if "units" in fz and not np.array_equal(np.sort(fz["units"]), np.sort(units_arr)): mism.append("units_arr")
        if "wt" in fz and len(fz["wt"]) == len(all_y) and not np.array_equal(fz["wt"], np.concatenate([test_data[u]["wt"] for u in TEST])): mism.append("wt")
        if "y" in fz and len(fz["y"]) == len(all_y) and not np.array_equal(fz["y"], all_y): mism.append("y")
        if "yl" in fz and len(fz["yl"]) == len(all_yl) and not np.array_equal(fz["yl"], all_yl): mism.append("yl")
    if mism:
        log(f"ASSERT_FULL42_FAIL {mism}")
        json.dump({"tag": TAG, "status": "failed", "reason": "assert_full42_fail", "mismatch": mism, "time": time.strftime("%F %T")}, open(f"{OD}/per_seed/{TAG}.FAILED.json", "w"))
        sys.exit(2)
    log(f"ASSERT_FULL42_PASS vs {os.path.basename(fc)}")
else:
    log("ASSERT_FULL42_PENDING full42 config absent（记录待核）")
class CNN_AE(nn.Module):
    def __init__(self, n_ch=14):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(n_ch, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 16, 3, padding=1), nn.ReLU())
        self.dec = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, n_ch, 3, padding=1))
    def forward(self, x): return self.dec(self.enc(x))
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
model = CNN_AE().cuda(); N_PARAMS = sum(p.numel() for p in model.parameters())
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
        opt.zero_grad(); loss.backward(); opt.step(); el += float(loss.item()) * len(idx)
    sch.step(); loss_curve.append(el / len(perm))
    if (ep + 1) % 10 == 0:
        vl = val_loss()
        if vl < best_vl:
            best_vl = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 10
            if bad >= PATIENCE: stop_ep = ep + 1; log(f"early stop @Ep{ep+1}"); break
    if (ep + 1) % 50 == 0: log(f"Ep{ep+1} loss={loss_curve[-1]:.4f}")
if best_state is not None: model.load_state_dict(best_state)
TRAIN_SECONDS = time.time() - t0; model.eval()
def score_set(T):
    sqs = []
    with torch.no_grad():
        for i in range(0, len(T), 256):
            xb = T[i:i + 256].cuda(); xh = model(xb); sqs.append(((xb - xh) ** 2).cpu().numpy())
    sq = np.concatenate(sqs); return p1a_eval.scores_max(sq), sq.mean(axis=2)
val_scores, _ = score_set(val_t)
all_s = np.concatenate([score_set(test_t[u])[0] for u in TEST])
all_ch = np.concatenate([score_set(test_t[u])[1] for u in TEST])
EV = p1a_eval.full_eval(all_s, val_scores, all_y, all_yl, units_arr)
log(f"{TAG}: composite5={EV['composite5']} thr={EV['threshold_p99']:.6f} ep={stop_ep}")
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
cfg = {"arm": "CNN-AE", "dataset": args.dataset, "variant": args.variant, "seed": args.seed, "W": W, "STR": STR,
       "EP": EP, "BS": BS, "LR": LR, "WD": WD, "PATIENCE": PATIENCE, "loss": "L1", "optimizer": "AdamW",
       "architecture": "Conv1d 14->32->16/16->32->14 k3p1 ReLU", "n_params": N_PARAMS, "early_stop_ep": stop_ep,
       "strict_stats": STATS_META, "train_windows": len(train_windows_all), "val_windows": len(val_windows),
       "test_windows": int(len(all_y)), "train_units": tu, "test_units": TEST, "noncross_flight": True,
       "commit": commit, "threshold_p99": EV["threshold_p99"], "train_seconds": TRAIN_SECONDS}
json.dump(cfg, open(f"{OD}/configs/{TAG}.json", "w"), indent=2, default=str)
torch.save({"model": model.state_dict(), "mx": mx, "sx": sx, "mw": mw, "sw": sw, "threshold_p99": EV["threshold_p99"], "seed": args.seed, "commit": commit}, f"{OD}/checkpoints/{TAG}.pt")
np.savez(f"{OD}/raw_scores/{TAG}.npz", scores=all_s, scores_ch=all_ch, y=all_y, yl=all_yl, val_scores=val_scores, units=units_arr, wt=np.concatenate([test_data[u]["wt"] for u in TEST]))
ps = {"arm": TAG, "dataset": args.dataset, "variant": args.variant, "seed": args.seed, "method": "CNN-AE", "composite5": EV["composite5"],
      "converged": True, "train_seconds": TRAIN_SECONDS, "early_stop_ep": stop_ep, "loss_curve": loss_curve, "p1a_eval": EV,
      "strict_stats": STATS_META, "test_windows": int(len(all_y)), "config_path": f"{OD}/configs/{TAG}.json",
      "raw_score_path": f"{OD}/raw_scores/{TAG}.npz", "checkpoint_path": f"{OD}/checkpoints/{TAG}.pt"}
json.dump(ps, open(f"{OD}/per_seed/{TAG}.json", "w"), indent=2, default=str)
meta = {"tag": TAG, "dataset": args.dataset, "variant": args.variant, "arm": "cnnae", "seed": args.seed, "version": commit,
        "config_hash": hashlib.sha256(open(f"{OD}/configs/{TAG}.json", "rb").read()).hexdigest(),
        "train_units": tu, "test_units": TEST, "partition_hash": hashlib.sha256(json.dumps([tu, TEST]).encode()).hexdigest(),
        "n_windows": int(len(all_y)), "status": "converged", "composite5": EV["composite5"], "noncross_flight": True}
mp = f"{OD}/first42_expected.json"
with open(f"{OD}/.manifest.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    m = json.load(open(mp)) if os.path.exists(mp) else {"tags": [], "items": {}}
    m.setdefault("items", {}); m.setdefault("tags", [])
    if TAG not in m["tags"]: m["tags"].append(TAG)
    m["items"][TAG] = meta
    json.dump(m, open(mp, "w"), ensure_ascii=False, indent=1)
    fcntl.flock(lk, fcntl.LOCK_UN)
log("T34_CNNAE_DONE")
