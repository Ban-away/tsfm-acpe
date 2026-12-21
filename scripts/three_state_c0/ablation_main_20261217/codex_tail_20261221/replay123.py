# -*- coding: utf-8 -*-
"""T19 AGTF30跨平台复现runner（自包含，不动p0_ncm；仅首种子42硬门控）。
AGTF30健康=hs==1（非DS02 cyc<3）；传感14ch+W与DS02同序（§8.1预检PASS）；strict-stats仅训练窗float64总体std。
Chronos-2全量微调+UnifiedHead(full/no-mod)，BS64/300ep/AdamW/cosine/WD0.001/encLR0.001/headLR0.005/clip1.0/MAE/KL0.001。
dev按Fc航程分层留出健康验证，test分区固定(18台)。p1a_eval共同评价。full ckpt。
硬约束：仅seed42；CODEX_RELEASED非空才其余；子进程失败→FAILED+exit；AWAITING由外层verify写。
用法: python t19_runner.py --variant HPTLPT --arm full --seed 42 --gpu 0 --out-dir <T19_AGTF30>
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, argparse, hashlib, h5py, shutil, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval
from ablation_lib import IdentityNorm, UnifiedHead, kl_divergence
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

def log(m): print(m, flush=True)
pa = argparse.ArgumentParser()
pa.add_argument("--variant", type=str, required=True, choices=["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"])
pa.add_argument("--arm", type=str, default="full", choices=["full", "no"])
pa.add_argument("--seed", type=int, required=True)
pa.add_argument("--gpu", type=str, default="0")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--ep", type=int, default=300)
pa.add_argument("--noncross-flight", action="store_true")
pa.add_argument("--unit-holdout", action="store_true")
args = pa.parse_args()
# 整机留出映射（Codex16:02核定,每Fc原编号升序前3台验证,其余训练,33/9/18互斥）
HOLDOUT_MAP = {"HPTLPT": {1: [5, 8, 14], 2: [6, 15, 18], 3: [7, 13, 16]},
               "HPT": {1: [1, 4, 7], 2: [5, 11, 14], 3: [9, 12, 18]},
               "LPCHPC": {1: [1, 4, 7], 2: [2, 8, 11], 3: [6, 9, 12]},
               "HPC": {1: [3, 6, 9], 2: [4, 7, 13], 3: [2, 5, 8]},
               "ALL": {1: [9, 15, 18], 2: [10, 13, 16], 3: [2, 5, 8]}}
OD = args.out_dir
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
def _release_files():
    # CODEX_RELEASED(task=t19)或USER_AUTHORIZED_RESERVE(captain自主mandate,task=t31_t19_multiseed)
    return [("CODEX_RELEASED", "t19", False), ("USER_AUTHORIZED_RESERVE", "t31_t19_multiseed", True)]
def released(seed, variant, arm):
    _commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    for fn, task, need_captain in _release_files():
        p = f"{OD}/{fn}"
        if not os.path.exists(p):
            continue
        try:
            sc = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if need_captain and sc.get("authorization_source") != "captain_autonomous_decision_under_general_user_mandate":
            continue
        if (sc.get("task") == task and seed in sc.get("seeds", [])
                and variant in sc.get("variants", []) and arm in sc.get("arms", [])
                and (not sc.get("version") or sc["version"] == _commit)):
            return True
    return False
def release_exists_for_seed(seed):
    for fn, task, need_captain in _release_files():
        p = f"{OD}/{fn}"
        if not os.path.exists(p):
            continue
        try:
            sc = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if need_captain and sc.get("authorization_source") != "captain_autonomous_decision_under_general_user_mandate":
            continue
        if sc.get("task") == task and seed in sc.get("seeds", []):
            return True
    return False
if args.seed != 42 and not release_exists_for_seed(args.seed):
    log(f"REJECTED seed={args.seed}: 仅首种子42，须CODEX_RELEASED按task/seeds/variants/arms范围明确放行+captain reassign"); sys.exit(2)
if args.seed != 42 and not released(args.seed, args.variant, args.arm):
    log(f"REJECTED seed={args.seed} variant={args.variant} arm={args.arm}: CODEX_RELEASED范围不匹配"); sys.exit(2)
if os.path.exists(f"{OD}/AWAITING_CODEX_RELEASE") and not release_exists_for_seed(args.seed):
    log("AWAITING_CODEX_RELEASE已存在且未范围放行，拒绝"); sys.exit(2)
# Codex20:09+调度补充：滚动容量门控（替代固定19GiB）+核查暂停。非HPTLPT待核查+滚动容量,不足等归档禁发车不跳过
# HPTLPT在训维持（bypass）;exit2权限拒非完成;不杀进程不重启（链阻塞等待）
# 滚动门控：os.statvfs字节,在途未写上界+下一项+临时文件+安全余量;mkdir原子预留锁防四卡竞态
_PER_ITEM_UPPER = int(0.95 * 1024**3)   # encoder456MiB+head8.5MiB+临时原子上界~0.92G取0.95G
_SAFETY = int(1.0 * 1024**3)
if args.variant != "HPTLPT":
    while True:
        if os.path.exists(f"{OD}/HOLD_NON_HPTLPT"):
            log(f"非HPTLPT {args.variant} HOLD待本轮核查,等待"); time.sleep(120); continue
        _rlock = f"{OD}/.capacity_reserve_lock"
        try:
            os.mkdir(_rlock)   # 原子预留锁,四卡并发串行核容量防竞态
        except FileExistsError:
            time.sleep(5); continue
        try:
            _ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
            _inflight = sum(1 for l in _ps.split("\n") if "t19_runner.py" in l and "grep" not in l)
            _st = os.statvfs("/root/autodl-tmp"); _fb = _st.f_bavail * _st.f_frsize
            _need = _inflight * _PER_ITEM_UPPER + _PER_ITEM_UPPER + _SAFETY   # 在途未写上界+下一项+临时+安全
            if _fb >= _need:
                log(f"滚动容量门控通过: free={_fb/1024**3:.2f}GiB>=在途{_inflight}×0.95+下一项0.95+安全1={_need/1024**3:.2f}GiB")
                break
            log(f"滚动容量门控: free={_fb/1024**3:.2f}GiB<在途{_inflight}×0.95+下一项0.95+安全1={_need/1024**3:.2f}GiB,等归档释放（禁发车不跳过）")
        finally:
            os.rmdir(_rlock)
        time.sleep(120)

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
W = 60; STR = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
BS = 64; EP = args.ep; LR_ENC = 0.001; LR_HEAD = 0.005; WD = 0.001; GRAD_CLIP = 1.0; KL_WEIGHT = 0.001
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DATA = f"/root/autodl-tmp/data/AGTF30/AGTF30_{args.variant}.h5"
TAG = f"t19_{args.variant}_{args.arm}_s{args.seed}"
USE_FILM = (args.arm == "full")
try:
    os.mkdir(f"{OD}/.lock_{TAG}")   # per-tag原子锁防同tag重入（TAG定义后）
except FileExistsError:
    log(f"[{TAG}] 锁存在（重入防护），退出"); sys.exit(0)
T_START = time.time()

# ===== AGTF30数据加载（健康=hs==1，dev按Fc分层验证，test固定）=====
f = h5py.File(DATA, "r")
A_dev = f["A_dev"][:]; A_test = f["A_test"][:]
Xs_dev = f["X_s_dev"][:]; Xs_test = f["X_s_test"][:]
W_dev = f["W_dev"][:]; W_test = f["W_test"][:]
units_meta = f["units"][:]
dev_units = sorted(np.unique(A_dev[:, 0]).astype(int).tolist())
test_units = sorted(np.unique(A_test[:, 0]).astype(int).tolist())
assert not (set(dev_units) & set(test_units)), "dev/test重叠"
# Fc航程类（units结构化）
fc_of = {int(u["unit"]): int(u["Fc"]) for u in units_meta}

def unit_rows(u, sp):
    A = A_dev if sp == "dev" else A_test
    Xs = Xs_dev if sp == "dev" else Xs_test
    Wm = W_dev if sp == "dev" else W_test
    m = A[:, 0] == u
    idx = np.flatnonzero(m)
    return dict(X=Xs[m].astype(np.float32), W=Wm[m, :N_W].astype(np.float32),
                cyc=A[m, 1].astype(int), hs=A[m, 3].astype(float),
                Fc=A[m, 2].astype(int), first_row=int(idx[0]), n_rows=int(m.sum()))

def healthy_windows(ud):
    X, hs, cyc = ud["X"], ud["hs"], ud["cyc"]
    wt = [t for t in range(W - 1, len(X), STR)]
    hw = [t for t in wt if t + 1 < len(hs) and hs[t + 1] == 1]   # 健康=hs==1
    return hw

# 训练窗（dev健康），按Fc分层留出验证（每Fc类前20%健康窗为验证）
train_windows_all = []; val_windows = []
dev_health = {u: healthy_windows(unit_rows(u, "dev")) for u in dev_units}
original_healthy_total = sum(len(v) for v in dev_health.values())
# 下采样协议(a)：Fc分层至DS02可比量~2142健康窗，固定种子，保留全量索引可回退
TARGET_HEALTHY = 2142; DS_SEED = 20261220
rs = np.random.RandomState(DS_SEED)
fc_groups = {fc: [u for u in dev_units if fc_of[u] == fc] for fc in sorted(set(fc_of[u] for u in dev_units))}
downsampled = {}; full_indices = {}; per_unit_count = {}
for fc, fc_units in fc_groups.items():
    fc_target = int(round(TARGET_HEALTHY * len(fc_units) / len(dev_units)))
    per_unit = max(1, fc_target // len(fc_units))
    for u in fc_units:
        hw = dev_health[u]; full_indices[u] = hw
        if len(hw) > per_unit:
            sel = sorted(rs.choice(len(hw), per_unit, replace=False).tolist())
            downsampled[u] = [hw[i] for i in sel]
        else:
            downsampled[u] = hw
        per_unit_count[u] = len(downsampled[u])
np.savez(f"{OD}/checkpoints/{TAG}_window_indices.npz",
         **{f"full_u{u}": np.array(full_indices[u]) for u in dev_units},
         **{f"ds_u{u}": np.array(downsampled[u]) for u in dev_units})
# 先冻结原train/val归属（按旧Fc顺序固定val_set），之后各分区各自筛除cross-flight（不补抽不重分）
_cyc_map = {u: unit_rows(u, "dev")["cyc"] for u in dev_units}
def _nc_ok(u, t):
    cyc = _cyc_map[u]
    return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
train_keys = []; val_keys = []; orig_val_keys = []; orig_train_keys = []
holdout_units = sorted(u for fc in HOLDOUT_MAP[args.variant] for u in HOLDOUT_MAP[args.variant][fc])
train_unit_list = [u for u in dev_units if u not in holdout_units]
if args.unit_holdout:
    # 整机留出：holdout机组窗全归val,其余全归train（33/9互斥,冻结原抽样不补抽）
    val_set = {(u, t) for u in holdout_units for t in downsampled[u]}
    train_set = {(u, t) for u in train_unit_list for t in downsampled[u]}
else:
    val_set = set(); train_set = set()
    for fc, fc_units in fc_groups.items():
        fc_hw = [(u, t) for u in fc_units for t in downsampled[u]]
        nv = max(1, int(len(fc_hw) * 0.2))
        val_set.update(fc_hw[:nv]); train_set.update(fc_hw[nv:])
orig_val_keys.extend(sorted(val_set)); orig_train_keys.extend(sorted(train_set))
if args.noncross_flight:
    val_set = {(u, t) for (u, t) in val_set if _nc_ok(u, t)}
    train_set = {(u, t) for (u, t) in train_set if _nc_ok(u, t)}
val_keys.extend(sorted(val_set)); train_keys.extend(sorted(train_set))
for u in dev_units:
    ud = unit_rows(u, "dev")
    for t in downsampled[u]:
        if (u, t) in val_set:
            val_windows.append((ud["X"][t - W + 1:t + 1], ud["W"][t - W + 1:t + 1].mean(0)))
        elif (u, t) in train_set:
            train_windows_all.append((ud["X"][t - W + 1:t + 1], ud["W"][t - W + 1:t + 1].mean(0)))
# 键交集逐窗自检：确认无窗跨分区移动（val⊆原val,train⊆原train,互不移动）
_vk = set(val_keys); _tk = set(train_keys); _ovk = set(orig_val_keys); _otk = set(orig_train_keys)
KEY_CHECK = {"val_subset_orig_val": _vk <= _ovk, "train_subset_orig_train": _tk <= _otk,
             "val_into_orig_train": sorted(_vk & _otk), "train_into_orig_val": sorted(_tk & _ovk),
             "n_val": len(_vk), "n_train": len(_tk),
             "no_cross_partition_move": (_vk <= _ovk) and (_tk <= _otk) and not (_vk & _otk) and not (_tk & _ovk)}
np.savez(f"{OD}/checkpoints/{TAG}_partition_keys.npz",
         train_keys=np.array(train_keys, dtype=object), val_keys=np.array(val_keys, dtype=object),
         orig_train_keys=np.array(orig_train_keys, dtype=object), orig_val_keys=np.array(orig_val_keys, dtype=object))
log(f"{args.variant} KEY_CHECK no_cross_partition_move={KEY_CHECK['no_cross_partition_move']} n_train={len(_tk)} n_val={len(_vk)}")
DOWNSAMPLE_META = {"protocol": "a_Fc_stratified_to_DS02_comparable", "target_healthy_total": TARGET_HEALTHY,
                   "downsample_seed": DS_SEED, "original_healthy_total": original_healthy_total,
                   "downsampled_healthy_total": sum(per_unit_count.values()),
                   "stratification": "Fc航程类按dev机组数比例分配,机组内固定种子随机抽样",
                   "per_unit_count": {str(u): per_unit_count[u] for u in dev_units},
                   "noncross_flight": args.noncross_flight, "freeze_split_before_filter": True,
                   "key_check": KEY_CHECK,
                   "full_indices_saved": f"{OD}/checkpoints/{TAG}_window_indices.npz", "rollback_available": True}
log(f"{args.variant}: dev={len(dev_units)} test={len(test_units)} orig_healthy={original_healthy_total} downsampled={sum(per_unit_count.values())} train_win={len(train_windows_all)} val_win={len(val_windows)}")

# strict-stats：仅训练窗float64总体std+1e-6
_tr = np.stack([xw for xw, _ in train_windows_all]).astype(np.float64)
_tc = np.stack([ww for _, ww in train_windows_all]).astype(np.float64)
mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
STATS_HASH = hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest()
STATS_META = {"n_train_windows": len(train_windows_all), "n_sample_points": int(_tr.shape[0] * _tr.shape[1]),
              "accum_dtype": "float64", "std_definition": "population(ddof=0)+1e-6",
              "sensor_reduce_axes": "(window,time)", "cond_reduce_axes": "(window,)",
              "stats_sha256": STATS_HASH, "health_criterion": "hs==1", "fit_after_split": True}
log(f"strict-stats hash={STATS_HASH[:16]} n_points={STATS_META['n_sample_points']}")

def mk(xw, ww):
    s = torch.tensor(((xw - mx) / sx).T, dtype=torch.float32)
    c = torch.tensor((ww - mw) / sw, dtype=torch.float32)
    return s, c
train_tensors = [mk(xw, ww) for xw, ww in train_windows_all]
val_tensors = [mk(xw, ww) for xw, ww in val_windows]

# test数据（固定test分区，标签hs onset）
test_data = {}
cross_flight_total = 0
for u in test_units:
    ud = unit_rows(u, "test"); X, hs, cyc = ud["X"], ud["hs"], ud["cyc"]
    wt = np.array([t for t in range(W - 1, len(X) - 1, STR)])   # T19原网格测试从59起,上界len-1（Codex16:04）
    if args.noncross_flight:
        wt = np.array([t for t in wt if cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]])
    assert (wt + 1 <= len(X)).all(), f"{args.variant} u{u} 末窗wt+1越界"   # 边界核实
    assert (wt - W + 1 >= 0).all(), f"{args.variant} u{u} 窗首越界"
    z = np.flatnonzero(hs == 0); t_s = int(z[0]) if len(z) else len(X)
    y = (wt + 1) >= t_s; yl = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    cross = int((cyc[wt - W + 1] != cyc[wt]).sum())   # 跨航班窗数（口径记录）
    cross_flight_total += cross
    test_data[u] = {"X": X, "W": ud["W"], "wt": wt, "y": y, "yl": yl, "t_s": t_s, "cross_flight": cross}
log(f"{args.variant}: test边界核实PASS(wt+1<=len) 跨航班窗总数={cross_flight_total}（口径：窗可跨航班边界,连续秒级采样）")
# 存真实三分区键之test_keys（train/val键见_partition_keys.npz）
_test_keys = [(u, int(t)) for u in test_units for t in test_data[u]["wt"]]
np.savez(f"{OD}/checkpoints/{TAG}_test_keys.npz", test_keys=np.array(_test_keys, dtype=object))

# ===== 模型 =====
torch.manual_seed(args.seed); np.random.seed(args.seed)
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=USE_FILM, use_vae=True,
                   concat=False, film_mode="full", vae_mode="legacy", ns_out=None).cuda()

import random
base='/root/autodl-tmp/code/runs/ablation_main_20261217/T19_multiseed'
pre=base+'/checkpoints/'+TAG
with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),np.core.multiarray.scalar]):
    ck=torch.load(pre+'.head.pt',map_location='cpu',weights_only=True)
pipe.model.load_state_dict(torch.load(pre+'.encoder.pt',map_location='cpu',weights_only=True))
head.load_state_dict(ck['head'])
pipe.model.eval();head.eval()
rng=ck['eval_rng']
random.setstate((3,tuple(rng['python']),rng['python_gauss']))
np.random.set_state(('MT19937',np.array(rng['numpy_key'],dtype='uint32'),rng['numpy_pos'],rng['numpy_has_gauss'],rng['numpy_cached_gauss']))
torch.set_rng_state(torch.tensor(rng['torch'],dtype=torch.uint8))
torch.cuda.set_rng_state(torch.tensor(rng['cuda'],dtype=torch.uint8))
def score(T_list):
    sqs = []
    with torch.no_grad():
        for bi in range(0, len(T_list), 32):
            idx = list(range(bi, min(bi + 32, len(T_list)))); B = len(idx)
            ctxs = torch.stack([T_list[i][0] for i in idx]).cuda()
            conds = torch.stack([T_list[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sqs.append(((ctxs - xh) ** 2).cpu().numpy())
    sq = np.concatenate(sqs)   # (N,14,60)
    ch = sq.mean(axis=2)   # ③逐通道channel_residual (N,14)
    return p1a_eval.scores_max(sq), ch
val_scores, val_channel = score(val_tensors)   # ③val_channel
thr = float(np.percentile(val_scores, 99, method="linear"))   # max rule阈值
# ②per-rule独立标定：max/前三均值/全通道均值各用自身val_channel标定各自P99（非共用orig thr）
val_top3 = np.sort(val_channel, axis=1)[:, -3:].mean(axis=1)
val_all = val_channel.mean(axis=1)
thr_top3 = float(np.percentile(val_top3, 99, method="linear"))
thr_all = float(np.percentile(val_all, 99, method="linear"))
test_s = []; test_ch = []; test_y = []; test_yl = []; test_u = []; test_wt = []
for u in test_units:
    td = test_data[u]
    T_list = [mk(td["X"][t - W + 1:t + 1], td["W"][t - W + 1:t + 1].mean(0)) for t in td["wt"]]
    s, ch = score(T_list)
    test_s.append(s); test_ch.append(ch); test_y.append(td["y"]); test_yl.append(td["yl"])
    test_u.append(np.full(len(td["wt"]), u)); test_wt.append(td["wt"])
test_s = np.concatenate(test_s); test_ch = np.concatenate(test_ch); test_y = np.concatenate(test_y).astype(bool)
test_yl = np.concatenate(test_yl).astype(bool); test_u = np.concatenate(test_u); test_wt = np.concatenate(test_wt)
test_top3 = np.sort(test_ch, axis=1)[:, -3:].mean(axis=1)
test_all = test_ch.mean(axis=1)

orig=np.load(base+'/raw_scores/'+TAG+'.npz')
new=dict(scores=test_s,val_scores=val_scores,channel_residual=test_ch,val_channel=val_channel,units=test_u,wt=test_wt,y=test_y,yl=test_yl,test_top3=test_top3,val_top3=val_top3,test_all=test_all,val_all=val_all)
assert set(orig.files)==set(new)
results={k:dict(exact=(orig[k].shape==v.shape and orig[k].dtype==v.dtype and orig[k].tobytes()==v.tobytes()),max_delta=float(np.max(np.abs(orig[k].astype(float)-v.astype(float))))) for k,v in new.items()}
json.dump(results,open(OD+'/replay.json','w'),indent=2)
print(results)
sys.exit(0 if all(x['exact'] for x in results.values()) else 4)
