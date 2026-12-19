# -*- coding: utf-8 -*-
"""P1-C 在线推理基准 GPU版（交runner在t16间隙执行；协议与CPU版完全相同）。
用法：CUDA_VISIBLE_DEVICES=<空闲卡> OMP_NUM_THREADS=4 python p1c_online_benchmark_gpu.py
完整编码器+检测头连续单窗推理（batch=1，单次重参数采样，seed42重新播种）：
预热50窗后单窗延迟中位数/P95、吞吐、RSS与显存峰值、长期增长（前100 vs 后100）、
断点恢复（400窗重载ckpt+RNG续推分数逐位一致）、异常日志；固定窗口流(u11前800窗)对照离线npz
（注明RNG消耗顺序差异）；受控漂移预注册：T24 idx0，start_row=wt[500]+1，+3*sx[0]阶跃至800窗，无注入对照。
输出 P1C_event_online/online_benchmark_gpu.json + stream_scores_gpu.npz。
"""
import os, sys, io, json, time, resource
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/scripts/three_state_c0")
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch, torch.nn as nn
import h5py
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
from ablation_lib import UnifiedHead, IdentityNorm

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1C_event_online"
os.makedirs(OUT, exist_ok=True)
CKPT = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/checkpoints"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
SEED = 42; UNIT = 11; N_STREAM = 800; WARMUP = 50; RESTART_AT = 400
DEV = "cuda"
DRIFT = {"channel_idx": 0, "channel": "T24", "start_row": "wt[500]+1（窗501起全注入）",
         "direction": "+", "magnitude": "3*sx[0]", "shape": "step", "duration": "至流末800窗",
         "control": "同流无注入", "registered": "运行前固定"}

def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"): return int(line.split()[1]) / 1024.0

f = h5py.File(H5, "r")
At = f["A_test"][:]; Xt = f["X_s_test"][:]; Wt = f["W_test"][:]
f.close()
m = At[:, 0] == UNIT
X = Xt[m].astype(np.float32); Wm = Wt[m].astype(np.float32)
n = len(X)
wt = np.arange(59, n - 2, 60); wt = wt[wt >= 60][:N_STREAM]
head_ck = torch.load(f"{CKPT}/p1a_full_s{SEED}.head.pt", map_location="cpu", weights_only=False)
mx, sx, mw, sw = [np.asarray(head_ck[k], dtype=np.float32) for k in ["mx", "sx", "mw", "sw"]]
thr_global = float(np.percentile(np.load(f"/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/raw_scores/p1a_full_s{SEED}.npz")["val_scores"], 99, method="linear"))

def make_windows(Xsrc):
    xs, cs = [], []
    for t in wt:
        xs.append(torch.tensor(((Xsrc[t - 59:t + 1] - mx) / sx).T, dtype=torch.float32, device=DEV))
        cs.append(torch.tensor((Wm[t - 59:t + 1].mean(0) - mw) / sw, dtype=torch.float32, device=DEV))
    return xs, cs

def load_model():
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=DEV)
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split("."); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    enc = torch.load(f"{CKPT}/p1a_full_s{SEED}.encoder.pt", map_location="cpu", weights_only=False)
    sd = {k: v for k, v in enc.items() if hasattr(v, "shape")}  # 全部170张量键（含shared/input/output_patch_embedding）
    missing, unexpected = pipe.model.load_state_dict(sd, strict=False)
    head = UnifiedHead(head_ck["ns"], head_ck["dm"], head_ck["win"], head_ck["lat"], head_ck["cond_dim"],
                       0.2, use_film=head_ck["use_film"], use_vae=True, concat=head_ck["concat"],
                       film_mode=head_ck["film_mode"], vae_mode=head_ck["vae_mode"], ns_out=head_ck["ns_out"]).to(DEV)
    head.load_state_dict(head_ck["head"])
    pipe.model.eval(); head.eval()
    return pipe, head, {"missing": len(missing), "unexpected": len(unexpected)}

pipe, head, load_info = load_model()
assert load_info["missing"] == 0 and load_info["unexpected"] == 0, f"encoder装载不完整: {load_info}"

@torch.no_grad()
def score_window(x, c):
    ctx = x.unsqueeze(0)
    context = ctx.reshape(14, 60)
    gid = torch.zeros(14, dtype=torch.long, device=DEV)
    h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
    xh, mu, lv = head(h, c.unsqueeze(0))
    sq = (ctx - xh) ** 2
    return float(sq.mean(dim=2).max(dim=1)[0].item())

def stream(run_name, Xsrc, restart=False):
    global pipe, head
    xs, cs = make_windows(Xsrc)
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()
    lat, scores, anomalies = [], [], []
    rss0 = rss_mb(); t_start = time.time(); restarted = False
    for i in range(N_STREAM):
        if restart and i == RESTART_AT:
            rng = torch.get_rng_state(); rng_cuda = torch.cuda.get_rng_state()
            del pipe, head
            pipe, head, _ = load_model()
            torch.set_rng_state(rng); torch.cuda.set_rng_state(rng_cuda)
            restarted = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s = score_window(xs[i], cs[i])
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        if not np.isfinite(s): anomalies.append({"window": i, "score": s})
        scores.append(s)
        if i >= WARMUP: lat.append(dt)
    lat = np.array(lat)
    rec = {"run": run_name, "device": DEV, "gpu": torch.cuda.get_device_name(0),
           "n_stream": N_STREAM, "warmup": WARMUP,
           "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
           "latency_ms_mean": float(lat.mean()),
           "throughput_windows_per_s": (N_STREAM - WARMUP) / (lat.sum() / 1000),
           "wall_s": time.time() - t_start, "rss_start_mb": rss0, "rss_end_mb": rss_mb(),
           "rss_peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           "vram_peak_allocated_mb": torch.cuda.max_memory_allocated() / 1e6,
           "vram_peak_reserved_mb": torch.cuda.max_memory_reserved() / 1e6,
           "lat_first100_mean_ms": float(lat[:100].mean()), "lat_last100_mean_ms": float(lat[-100:].mean()),
           "anomalies": anomalies, "restarted": restarted, "load_info": load_info}
    return np.array(scores), rec

scores_main, rec_main = stream("main", X)
scores_restart, rec_restart = stream("restart", X, restart=True)
rec_main["restart_scores_identical_after_400"] = bool(np.array_equal(scores_main[RESTART_AT:], scores_restart[RESTART_AT:]))
off = np.load(f"/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/raw_scores/p1a_full_s{SEED}.npz")
off_u = off["scores"][off["units"] == UNIT][:N_STREAM]
diff = scores_main - off_u
offline_cmp = {"corr": float(np.corrcoef(scores_main, off_u)[0, 1]),
               "mean_abs_diff": float(np.abs(diff).mean()), "max_abs_diff": float(np.abs(diff).max()),
               "threshold_cross_agreement": float(((scores_main > thr_global) == (off_u > thr_global)).mean()),
               "rng_note": "离线=训练后RNG单次采样(batch32)；流=重播种seed42单次采样(batch1)；差异为采样噪声；inference_samples=1"}
Xdrift = X.copy(); start_row = int(wt[500]) + 1
Xdrift[start_row:, 0] += 3.0 * float(sx[0])
scores_drift, rec_drift = stream("drift", Xdrift)
DRIFT["start_row_value"] = start_row; DRIFT["magnitude_value"] = 3.0 * float(sx[0])

def fa_events(scores, b=300, k=3):
    hit = scores > thr_global; hit[:b] = False
    runs = []; inr = False
    for i in range(len(hit) + 1):
        if i < len(hit) and hit[i]:
            if not inr: a = i; inr = True
        else:
            if inr: runs.append((a, i)); inr = False
    return [(a, a + k - 1, e) for a, e in runs if e - a >= k]

ev_ctrl = fa_events(scores_main); ev_drift = fa_events(scores_drift)
drift_report = {"protocol": DRIFT, "control_fa_total": len(ev_ctrl), "drift_fa_total": len(ev_drift),
                "control_fa_post_injection_windows501_800": sum(1 for a, c, e in ev_ctrl if a >= 501),
                "drift_fa_post_injection_windows501_800": sum(1 for a, c, e in ev_drift if a >= 501),
                "drift_first_fa_confirm_window": (ev_drift[0][1] if ev_drift else None),
                "note": "u11前800窗全健康，所有事件均为误报"}
np.savez(f"{OUT}/stream_scores_gpu.npz", main=scores_main, restart=scores_restart, drift=scores_drift,
         offline=off_u, wt=wt, thr_global=thr_global)
json.dump({"benchmark_main": rec_main, "benchmark_restart": rec_restart,
           "offline_comparison": offline_cmp, "drift": drift_report},
          open(f"{OUT}/online_benchmark_gpu.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({"main": {k: rec_main[k] for k in ["latency_ms_median", "latency_ms_p95", "throughput_windows_per_s", "vram_peak_allocated_mb", "restart_scores_identical_after_400"]},
                  "offline": offline_cmp, "drift_totals": [len(ev_ctrl), len(ev_drift)]}, ensure_ascii=False, indent=1))
print("DONE")