# -*- coding: utf-8 -*-
"""t26 G4-repr发散诊断（独立目录G4_repr_diag,仅seed42单次禁5种子,仅准备待空闲）。
G4原协议repr-film DS02 --ep300原调度CosineAnnealingLR(T_max=300)+诊断停(首非有限/原发散条件即留证停,最迟ep50)。
重点ep9附近逐批表征调制前后激活/缩放偏移/潜变量/重构/KL/分模块梯度捕首异常(已有轮级ep6 KL spike/ep9爆炸)。
复用concat/resid s42记录对照。版本5f7c72a/p0SHA8835088/RNG/超参不变,外层退出码另存。
用法: python t26_g4_repr_diag.py --gpu 0 --out-dir <G4_repr_diag>
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, argparse, hashlib, random, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_lib import IdentityNorm, UnifiedHead, RepFiLM, kl_divergence
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load
from tsfm_acpe.data.windowing import window_ends
def log(m): print(m, flush=True)
def np_rng_full():
    st = np.random.get_state()
    return {"algo": st[0], "key": st[1].tolist(), "pos": int(st[2]), "has_gauss": int(st[3]), "cached_gauss": float(st[4])}
def py_rng_full():
    st = random.getstate()
    return {"version": st[0], "internal": list(st[1]), "gauss_next": st[2]}
pa = argparse.ArgumentParser()
pa.add_argument("--seed", type=int, default=42)
pa.add_argument("--gpu", type=str, default="0")
pa.add_argument("--out-dir", type=str, required=True)
pa.add_argument("--max-diag-ep", type=int, default=50)
args = pa.parse_args()
OD = args.out_dir
for sub in ["configs", "logs", "diag_batches", "per_seed"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
TAG = f"diag_G4_repr_s{args.seed}"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
W = 60; STR = 60; N_S = 14; N_W = 4; LATENT = 64; D_M = 768
BS = 64; EP = 300; LR_ENC = 0.001; LR_HEAD = 0.005; WD = 0.001; GRAD_CLIP = 1.0; KL_WEIGHT = 0.001
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"; T_START = time.time()
cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
# 诊断不用标签,移除正式cache_v2_p0a调用禁写正式缓存（Codex19:22⑤缓存隔离）
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
# 原G4协议（非noncross/非strict-stats）：健康cyc<3窗1715/427,全局统计（原p0_ncm非strict路径）
train_windows_all = []; val_windows = []; all_X = []; all_W = []; train_keys = []
for u in tu:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :N_W], ud["cyc"]
    all_X.append(X); all_W.append(Wm)
    uw = [(t, X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)) for t in window_ends(X.shape[0], W, 1, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2))
    val_windows.extend((xw, ww) for t, xw, ww in uw[:nv]); train_windows_all.extend((xw, ww) for t, xw, ww in uw[nv:])
    train_keys.extend((int(u), int(t)) for t, xw, ww in uw[nv:])   # 真实(unit,wt)批键表
ax = np.concatenate(all_X); aw = np.concatenate(all_W)
mx = ax.mean(0); sx = ax.std(0) + 1e-6; mw = aw.mean(0); sw = aw.std(0) + 1e-6
STATS_HASH = hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest()
def mk(xw, ww):
    return torch.tensor(((xw - mx) / sx).T, dtype=torch.float32), torch.tensor((ww - mw) / sw, dtype=torch.float32)
train_tensors = [mk(xw, ww) for xw, ww in train_windows_all]
log(f"DS02 repr(原G4) train={len(train_tensors)} val={len(val_windows)} stats_hash={STATS_HASH[:16]}")
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
RNG_INIT = {"torch": torch.get_rng_state().tolist(), "numpy": np_rng_full(), "python": py_rng_full()}
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.0, use_film=False, use_vae=True, concat=False, film_mode="full", vae_mode="legacy", ns_out=None).cuda()   # 原G4 repr-film: latent FiLM关
rep_film = RepFiLM(N_W, D_M).cuda()   # 表征级FiLM 768维（head后建,原初始化顺序/RNG）
head_params = list(head.parameters()) + list(rep_film.parameters())
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC}, {"params": head_params, "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
def grad_norms():
    g = {}
    for name, mod in [("encoder", pipe.model), ("rep_film", rep_film), ("head", head)]:
        tot = 0.0; n = 0
        for p in mod.parameters():
            if p.grad is not None:
                tot += float(p.grad.detach().norm() ** 2); n += 1
        g[name] = tot ** 0.5 if n else None
    return g
prev_batch = None; first_anomaly = None; stop_ep = EP; stop_reason = None
prev_rng = None; last_ckpt = None
for ep in range(EP):
    # 固定路径滚动原子替换ckpt（仅留最近1份,禁逐轮累积,Codex19:25①）;含完整encoder+head+rep_film+opt+调度器+全RNG可回放②
    last_ckpt = f"{OD}/diag_batches/{TAG}_last_ckpt.pt"
    _tmp = last_ckpt + ".tmp"
    torch.save({"encoder": pipe.model.state_dict(), "head": head.state_dict(), "rep_film": rep_film.state_dict(),
                "opt": opt.state_dict(), "scheduler": sch.state_dict(), "ep": ep + 1,
                "rng_torch": torch.get_rng_state().tolist(), "rng_cuda": torch.cuda.get_rng_state().tolist(),
                "rng_numpy": np_rng_full(), "rng_python": py_rng_full()}, _tmp)
    os.replace(_tmp, last_ckpt)
    perm = np.random.permutation(len(train_tensors)); pipe.model.train(); head.train(); rep_film.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi + BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            h_before = float(h.detach().abs().max())
            film_params = rep_film.film(conds)   # 缩放偏移Tensor(B,2*D_M)
            h = rep_film(h, conds, N_S)   # 表征调制
            xh, mu, lv = head(h, conds)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1, 2)).mean()
            kl = kl_divergence(mu, lv); loss = r + KL_WEIGHT * kl
            batch_rec = {"ep": ep + 1, "batch": bi // BS,
                         "sample_keys": [train_keys[i] for i in idx], "sample_idx": idx.tolist(),   # 真实(unit,wt)
                         "repr_h_before_absmax": h_before, "repr_h_after_absmax": float(h.detach().abs().max()),
                         "film_scale_absmax": float(film_params[:, :D_M].detach().abs().max()),
                         "film_shift_absmax": float(film_params[:, D_M:].detach().abs().max()),
                         "mu_min": float(mu.detach().min()), "mu_max": float(mu.detach().max()),
                         "lv_min": float(lv.detach().min()), "lv_max": float(lv.detach().max()),
                         "sigma_max": float(torch.exp(0.5 * lv.detach()).max()),
                         "recon_loss": float(r.detach()), "kl": float(kl.detach()), "loss": float(loss.detach()),
                         "xh_absmax": float(xh.detach().abs().max())}
            # 反向前分段检测（原协议发散loss非有限/>1e6留证停）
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
            # 更新前拦非有限梯度（NaN/Inf留证停）
            grad_finite = all(torch.isfinite(p.grad).all() for m in (pipe.model, rep_film, head) for p in m.parameters() if p.grad is not None)
            if not grad_finite and first_anomaly is None:
                batch_rec["phase"] = "pre_update_nonfinite_grad"
                first_anomaly = {"ep": ep + 1, "batch": bi // BS, "record": batch_rec, "prev_batch": prev_batch,
                                 "prev_batch_rng": prev_rng, "recoverable_ckpt": last_ckpt,
                                 "rng_torch": torch.get_rng_state().tolist(), "rng_cuda": torch.cuda.get_rng_state().tolist(),
                                 "rng_numpy": np_rng_full(), "rng_python": py_rng_full()}
                json.dump(first_anomaly, open(f"{OD}/diag_batches/{TAG}_first_anomaly.json", "w"), default=str)
                stop_ep = ep + 1; stop_reason = "non_finite_or_divergence"; log(f"NONFINITE_GRAD ep{ep+1}"); break
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            batch_rec["grad_norms_after_clip"] = grad_norms()
            opt.step()
            adam_finite = all(torch.isfinite(st[k]).all() for st in opt.state.values() for k in ("exp_avg", "exp_avg_sq") if k in st)
            batch_rec["adamw_state_finite"] = adam_finite
            batch_rec["lr"] = sch.get_last_lr()
            if not adam_finite and first_anomaly is None:
                batch_rec["phase"] = "post_update_adamw_nonfinite"
                first_anomaly = {"ep": ep + 1, "batch": bi // BS, "record": batch_rec, "prev_batch": prev_batch,
                                 "prev_batch_rng": prev_rng, "recoverable_ckpt": last_ckpt}
                json.dump(first_anomaly, open(f"{OD}/diag_batches/{TAG}_first_anomaly.json", "w"), default=str)
                stop_ep = ep + 1; stop_reason = "non_finite_or_divergence"; log(f"ADAMW_NONFINITE ep{ep+1}"); break
        # 1e4辅助告警仅预警不冒充原协议发散（原发散=loss非有限/>1e6）
        if batch_rec["kl"] > 1e4 or batch_rec["repr_h_after_absmax"] > 1e4 or batch_rec["mu_max"] > 1e4 or batch_rec["lv_max"] > 1e4:
            log(f"AUX_WARNING ep{ep+1} batch{bi//BS} kl={batch_rec['kl']:.1f} repr_after={batch_rec['repr_h_after_absmax']:.1f}（预警非停止）")
        prev_rng = {"torch": torch.get_rng_state().tolist(), "cuda": torch.cuda.get_rng_state().tolist(),
                    "numpy": np_rng_full(), "python": py_rng_full()}
        prev_batch = batch_rec
        # ep9附近逐批全存（重点ep6-12）
        if 6 <= ep + 1 <= 12 or (bi // BS) % 20 == 0:
            json.dump(batch_rec, open(f"{OD}/diag_batches/{TAG}_ep{ep+1}_b{bi//BS}.json", "w"), default=str)
    sch.step()
    if first_anomaly is not None:
        break
    if ep + 1 >= args.max_diag_ep:
        stop_ep = ep + 1; stop_reason = "max_diag_ep_reached_no_anomaly"; break
    if (ep + 1) % 5 == 0:
        log(f"ep{ep+1} loss={float(loss.detach()):.4f} kl={float(kl.detach()):.4f} ({time.time()-T_START:.0f}s)")
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
summary = {"tag": TAG, "seed": args.seed, "version": commit,
           "p0_ncm_sha": hashlib.sha256(open("/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py", "rb").read()).hexdigest(),
           "script_sha": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
           "EP_schedule": 300, "T_max": 300, "stop_ep": stop_ep, "stop_reason": stop_reason,
           "first_anomaly_saved": first_anomaly is not None, "stats_hash": STATS_HASH, "rng_init": RNG_INIT,
           "train_windows": len(train_tensors), "val_windows": len(val_windows), "diag_seconds": time.time() - T_START,
           "note": "G4 repr-film 768维表征调制,重点ep6 KL spike/ep9爆炸,复用concat/resid s42对照"}
json.dump(summary, open(f"{OD}/per_seed/{TAG}_diag_summary.json", "w"), indent=2, default=str)
exit_code = 3 if stop_reason == "non_finite_or_divergence" else 0
json.dump({"tag": TAG, "outer_exit_code": exit_code, "stop_reason": stop_reason, "time": time.strftime("%F %T")},
          open(f"{OD}/per_seed/{TAG}.outer_exit.json", "w"))
log(f"T26_DIAG_DONE stop_ep={stop_ep} reason={stop_reason} exit={exit_code}")
sys.exit(exit_code)
