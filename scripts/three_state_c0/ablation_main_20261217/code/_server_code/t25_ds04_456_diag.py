# -*- coding: utf-8 -*-
"""t25 DS04-456发散诊断（独立目录DS04_456_diag,禁写正式目录,仅准备待空闲）。
原协议full/no seed456,版本5f7c72a/p0SHA8835088/RNG/批次序/LR/裁剪/超参不变。
--ep300保留CosineAnnealingLR(T_max=300)原调度轨迹+诊断停(首次非有限或原发散条件loss>1e6即留证停,最迟ep50,禁--ep50改调度)。
逐批监测样本键/编码器输出/mu/lv极值/采样/FiLM前后激活/重构KL分量/反向前损失/更新前各模块梯度/更新后参数优化器态,
存首异常+前一批+RNG,避免额外消耗随机数,外层退出码另存。
用法: python t25_ds04_456_diag.py --arm full --gpu 0 --out-dir <DS04_456_diag>
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, argparse, hashlib, random, h5py
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_lib import IdentityNorm, UnifiedHead, kl_divergence
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
def log(m): print(m, flush=True)
def np_rng_full():
    # 完整NumPy RNG元组（MT19937+key+pos+has_gauss+cached_gauss,Codex19:30①跨轮回放）
    st = np.random.get_state()
    return {"algo": st[0], "key": st[1].tolist(), "pos": int(st[2]), "has_gauss": int(st[3]), "cached_gauss": float(st[4])}
def py_rng_full():
    st = random.getstate()
    return {"version": st[0], "internal": list(st[1]), "gauss_next": st[2]}
pa = argparse.ArgumentParser()
pa.add_argument("--arm", type=str, required=True, choices=["full", "no"])
pa.add_argument("--seed", type=int, default=456)
pa.add_argument("--gpu", type=str, default="0")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--max-diag-ep", type=int, default=50)
args = pa.parse_args()
OD = args.out_dir
for sub in ["configs", "logs", "diag_batches", "per_seed"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
TAG = f"diag_DS04_{args.arm}_s{args.seed}"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
W = 60; STR = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
BS = 64; EP = 300; LR_ENC = 0.001; LR_HEAD = 0.005; WD = 0.001; GRAD_CLIP = 1.0; KL_WEIGHT = 0.001
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
USE_FILM = (args.arm == "full")
T_START = time.time()
# DS04官方分区+noncross+strict-stats（复现round2协议）
cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5", "data.dataset": "DS04"})
adapter = get_adapter(cfg_data)
# 诊断不用标签（健康cyc<3窗）,移除正式cache_v2_p0a调用禁写正式缓存（Codex19:22⑤缓存隔离）
_us = adapter.all_units_in_file()
tu = sorted(u for u, sp in _us if sp == "dev"); TEST = sorted(u for u, sp in _us if sp == "test")
def nc(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
train_windows_all = []; val_windows = []; train_keys = []
for u in tu:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :N_W], ud["cyc"]
    uw = [(t, X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)) for t in window_ends(X.shape[0], W, 1, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2))
    val_windows.extend((xw, ww) for t, xw, ww in uw[:nv] if nc(cyc, t))
    train_windows_all.extend((xw, ww) for t, xw, ww in uw[nv:] if nc(cyc, t))
    train_keys.extend((int(u), int(t)) for t, xw, ww in uw[nv:] if nc(cyc, t))   # 真实(unit,wt)批键表
_tr = np.stack([xw for xw, _ in train_windows_all]).astype(np.float64)
_tc = np.stack([ww for _, ww in train_windows_all]).astype(np.float64)
mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
STATS_HASH = hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest()
def mk(xw, ww):
    return torch.tensor(((xw - mx) / sx).T, dtype=torch.float32), torch.tensor((ww - mw) / sw, dtype=torch.float32)
train_tensors = [mk(xw, ww) for xw, ww in train_windows_all]
log(f"DS04 train={len(train_tensors)} val={len(val_windows)} stats_hash={STATS_HASH[:16]}")
# 模型+优化器（原超参,RNG固定,批次序复现）
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
RNG_INIT = {"torch": torch.get_rng_state().tolist(), "numpy": np_rng_full(), "python": py_rng_full()}
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=USE_FILM, use_vae=True, concat=False, film_mode="full", vae_mode="legacy", ns_out=None).cuda()
# 真实z调制前后捕获（同前向hook,不新采样RNG不变,Codex19:30②;ablation_lib z*(1+g)+b）
_z_cap = {}
if USE_FILM:
    def _film_hook(mod, inp, out):
        gb = out.detach(); _z_cap["g"] = gb[:, :LATENT]; _z_cap["b"] = gb[:, LATENT:]
    head.film.register_forward_hook(_film_hook)
def _latent_hook(mod, inp, out):
    _z_cap["z_after"] = inp[0].detach()
head.from_latent.register_forward_hook(_latent_hook)
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC}, {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)   # T_max=300原调度轨迹
def grad_norms():
    g = {}
    for name, mod in [("encoder", pipe.model), ("head", head)]:
        tot = 0.0; n = 0
        for p in mod.parameters():
            if p.grad is not None:
                tot += float(p.grad.detach().norm() ** 2); n += 1
        g[name] = tot ** 0.5 if n else None
    return g
def param_stats():
    s = {}
    for name, mod in [("encoder", pipe.model), ("head", head)]:
        vals = [float(p.detach().abs().max()) for p in mod.parameters()]
        s[name + "_absmax"] = max(vals) if vals else None
    return s
prev_batch = None; first_anomaly = None; stop_ep = EP; stop_reason = None
prev_rng = None; last_ckpt = None
for ep in range(EP):
    # 固定路径滚动原子替换ckpt（仅留最近1份,禁逐轮累积大权重,Codex19:25①）;含完整encoder+head+opt+调度器+全RNG可回放②
    last_ckpt = f"{OD}/diag_batches/{TAG}_last_ckpt.pt"
    _tmp = last_ckpt + ".tmp"
    torch.save({"encoder": pipe.model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                "scheduler": sch.state_dict(), "ep": ep + 1,
                "rng_torch": torch.get_rng_state().tolist(), "rng_cuda": torch.cuda.get_rng_state().tolist(),
                "rng_numpy": np_rng_full(), "rng_python": py_rng_full()}, _tmp)
    os.replace(_tmp, last_ckpt)   # 原子rename仅留最近1份
    perm = np.random.permutation(len(train_tensors)); pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi + BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            h_before_absmax = float(h.detach().abs().max())   # 调制前（编码器输出）
            xh, mu, lv = head(h, conds)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1, 2)).mean()
            kl = kl_divergence(mu, lv); loss = r + KL_WEIGHT * kl
            # 逐批监测记录（反向前,真实(unit,wt)批键+采样调制前后值,不额外消耗RNG）
            batch_rec = {"ep": ep + 1, "batch": bi // BS,
                         "sample_keys": [train_keys[i] for i in idx],   # 真实(unit,wt)映射
                         "sample_idx": idx.tolist(),
                         "encoder_out_absmax": h_before_absmax, "encoder_out_mean": float(h.detach().mean()),
                         "film_after_xh_absmax": float(xh.detach().abs().max()),   # 调制后重构
                         "mu_min": float(mu.detach().min()), "mu_max": float(mu.detach().max()),
                         "lv_min": float(lv.detach().min()), "lv_max": float(lv.detach().max()),
                         "sigma_max": float(torch.exp(0.5 * lv.detach()).max()),   # 采样尺度（不重采样避免RNG消耗）
                         "recon_loss": float(r.detach()), "kl": float(kl.detach()), "loss": float(loss.detach()),
                         "xh_absmax": float(xh.detach().abs().max())}
            # 实际z保存（from_latent输入即采样调制后实际z,同前向hook不二次采样,Codex21:34）
            _za = _z_cap.get("z_after")
            if _za is not None:
                batch_rec["z_actual_absmax"] = float(_za.abs().max()); batch_rec["z_actual_finite"] = bool(torch.isfinite(_za).all())
                if USE_FILM and "g" in _z_cap:
                    # 逆推z_before仅approximate（float32舍入/分母零g≈-1误判防护）,明确标记不用作首个非有限来源
                    denom = 1 + _z_cap["g"]
                    safe = denom.abs() > 1e-6
                    _zb = torch.where(safe, (_za - _z_cap["b"]) / torch.where(safe, denom, torch.ones_like(denom)), torch.zeros_like(_za))
                    batch_rec["z_before_approx_absmax"] = float(_zb.abs().max())
                    batch_rec["z_before_approximate"] = True   # 逆推近似,非实际z,不作非有限判据
                    batch_rec["z_before_denom_absmin"] = float(denom.abs().min())
            # 反向前分段检测（原协议发散条件loss非有限/loss>1e6即留证停,避免backward污染）
            if ((not torch.isfinite(loss)) or float(loss.detach()) > 1e6) and first_anomaly is None:
                batch_rec["phase"] = "pre_backward"
                first_anomaly = {"ep": ep + 1, "batch": bi // BS, "record": batch_rec, "prev_batch": prev_batch,
                                 "prev_batch_rng": prev_rng, "recoverable_ckpt": last_ckpt,
                                 "rng_torch": torch.get_rng_state().tolist(), "rng_cuda": torch.cuda.get_rng_state().tolist(),
                                 "rng_numpy": np_rng_full(), "rng_python": py_rng_full()}
                json.dump(first_anomaly, open(f"{OD}/diag_batches/{TAG}_first_anomaly.json", "w"), default=str)
                stop_ep = ep + 1; stop_reason = "non_finite_or_divergence"
                log(f"PRE_BACKWARD_ANOMALY ep{ep+1} batch{bi//BS} loss={float(loss.detach())}")
                break
            opt.zero_grad(); loss.backward()
            batch_rec["grad_norms_before_clip"] = grad_norms()
            # 更新前拦非有限梯度（NaN/Inf即留证停,Codex19:22）
            grad_finite = all(torch.isfinite(p.grad).all() for p in pipe.model.parameters() if p.grad is not None) and \
                          all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
            if not grad_finite and first_anomaly is None:
                batch_rec["phase"] = "pre_update_nonfinite_grad"
                first_anomaly = {"ep": ep + 1, "batch": bi // BS, "record": batch_rec, "prev_batch": prev_batch,
                                 "prev_batch_rng": prev_rng, "recoverable_ckpt": last_ckpt,
                                 "rng_torch": torch.get_rng_state().tolist(), "rng_cuda": torch.cuda.get_rng_state().tolist(),
                                 "rng_numpy": np_rng_full(), "rng_python": py_rng_full()}
                json.dump(first_anomaly, open(f"{OD}/diag_batches/{TAG}_first_anomaly.json", "w"), default=str)
                stop_ep = ep + 1; stop_reason = "non_finite_or_divergence"
                log(f"NONFINITE_GRAD ep{ep+1} batch{bi//BS}")
                break
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            batch_rec["grad_norms_after_clip"] = grad_norms()
            opt.step()
            # AdamW状态有限性（exp_avg/exp_avg_sq）
            adam_finite = True
            for st in opt.state.values():
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in st and not torch.isfinite(st[k]).all():
                        adam_finite = False
            batch_rec["adamw_state_finite"] = adam_finite
            batch_rec["param_absmax_after_update"] = param_stats()
            batch_rec["lr"] = sch.get_last_lr()
            if not adam_finite and first_anomaly is None:
                batch_rec["phase"] = "post_update_adamw_nonfinite"
                first_anomaly = {"ep": ep + 1, "batch": bi // BS, "record": batch_rec, "prev_batch": prev_batch,
                                 "prev_batch_rng": prev_rng, "recoverable_ckpt": last_ckpt}
                json.dump(first_anomaly, open(f"{OD}/diag_batches/{TAG}_first_anomaly.json", "w"), default=str)
                stop_ep = ep + 1; stop_reason = "non_finite_or_divergence"
                log(f"ADAMW_NONFINITE ep{ep+1} batch{bi//BS}")
                break
        # 1e4辅助告警仅预警不冒充原协议发散（原发散=loss非有限/>1e6,已在反向前/梯度/AdamW拦截）
        if batch_rec["mu_max"] > 1e4 or batch_rec["lv_max"] > 1e4 or batch_rec["encoder_out_absmax"] > 1e4:
            log(f"AUX_WARNING ep{ep+1} batch{bi//BS} mu_max={batch_rec['mu_max']:.1f} lv_max={batch_rec['lv_max']:.1f}（预警非停止）")
        # 前向前完整RNG+可恢复检查点（轻量,首异常前一批可回放,避免逐批写大权重）
        prev_rng = {"torch": torch.get_rng_state().tolist(), "cuda": torch.cuda.get_rng_state().tolist(),
                    "numpy": np_rng_full(), "python": py_rng_full()}
        prev_batch = batch_rec
        if (bi // BS) % 20 == 0:
            json.dump(batch_rec, open(f"{OD}/diag_batches/{TAG}_ep{ep+1}_b{bi//BS}.json", "w"), default=str)
    sch.step()
    if first_anomaly is not None:
        break
    if ep + 1 >= args.max_diag_ep:
        stop_ep = ep + 1; stop_reason = "max_diag_ep_reached_no_anomaly"
        log(f"诊断停 ep{ep+1} 无异常(最迟ep{args.max_diag_ep})")
        break
    if (ep + 1) % 10 == 0:
        log(f"ep{ep+1} loss={float(loss.detach()):.4f} ({time.time()-T_START:.0f}s)")
# 外层退出码另存+诊断摘要
import subprocess
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
summary = {"tag": TAG, "arm": args.arm, "seed": args.seed, "version": commit,
           "p0_ncm_sha": hashlib.sha256(open("/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py", "rb").read()).hexdigest(),
           "script_sha": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
           "EP_schedule": 300, "T_max": 300, "stop_ep": stop_ep, "stop_reason": stop_reason,
           "first_anomaly_saved": first_anomaly is not None, "stats_hash": STATS_HASH, "rng_init": RNG_INIT,
           "train_windows": len(train_tensors), "val_windows": len(val_windows), "diag_seconds": time.time() - T_START}
json.dump(summary, open(f"{OD}/per_seed/{TAG}_diag_summary.json", "w"), indent=2, default=str)
exit_code = 3 if stop_reason == "non_finite_or_divergence" else 0
json.dump({"tag": TAG, "outer_exit_code": exit_code, "stop_reason": stop_reason, "time": time.strftime("%F %T")},
          open(f"{OD}/per_seed/{TAG}.outer_exit.json", "w"))
log(f"T25_DIAG_DONE stop_ep={stop_ep} reason={stop_reason} exit={exit_code}")
sys.exit(exit_code)
