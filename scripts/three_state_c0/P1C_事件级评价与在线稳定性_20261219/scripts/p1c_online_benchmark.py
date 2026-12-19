# -*- coding: utf-8 -*-
"""P1-C 在线推理基准（CPU版；GPU版另脚本交runner在t16间隙执行）。
完整编码器+检测头连续单窗推理：预热50窗后记录单窗延迟中位数/P95、吞吐、RSS峰值、
长期增长（前100 vs 后100）、断点恢复（400窗处重载ckpt+RNG续推，分数须逐位一致）、异常日志。
固定窗口流（u11前800窗）对照P1-A离线npz分数，注明随机采样处理（离线=训练后RNG单次采样；
流=重新播种seed42单次采样；RNG消耗顺序不同→差异为采样噪声，报告偏差统计与越限一致率）。
受控漂移（预注册）：T24通道(idx0)，起始行=wt[500]+1（窗501起全注入），方向+，幅度+3*sx[0]，
阶跃持续至流末(800窗)，无注入对照同流。漂移/对照分数做事件回放（标定300窗剔除，全健康段→FA）。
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
DRIFT = {"channel_idx": 0, "channel": "T24", "start_row": "wt[500]+1（窗501起全注入）",
         "direction": "+", "magnitude": "3*sx[0]（严格健康训练std）", "shape": "step",
         "duration": "至流末800窗", "control": "同流无注入", "registered": "运行前固定"}
torch.set_num_threads(4)

def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024.0
    return None

# ---- 数据与标准化 ----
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
    xs = []; cs = []
    for t in wt:
        xw = (Xsrc[t - 59:t + 1] - mx) / sx
        xs.append(torch.tensor(xw.T, dtype=torch.float32))
        cs.append(torch.tensor((Wm[t - 59:t + 1].mean(0) - mw) / sw, dtype=torch.float32))
    return xs, cs

# ---- 模型装载 ----
def load_model():
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cpu")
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
                       film_mode=head_ck["film_mode"], vae_mode=head_ck["vae_mode"], ns_out=head_ck["ns_out"])
    head.load_state_dict(head_ck["head"])
    pipe.model.eval(); head.eval()
    return pipe, head, {"missing": len(missing), "unexpected": len(unexpected)}

pipe, head, load_info = load_model()
assert load_info["missing"] == 0 and load_info["unexpected"] == 0, f"encoder装载不完整: {load_info}"

@torch.no_grad()
def score_window(pipe, head, x, c):
    ctx = x.unsqueeze(0)  # (1,14,60)
    context = ctx.reshape(14, 60)
    gid = torch.zeros(14, dtype=torch.long)
    h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
    xh, mu, lv = head(h, c.unsqueeze(0))
    sq = (ctx - xh) ** 2
    return float(sq.mean(dim=2).max(dim=1)[0].item())

def stream(run_name, Xsrc, restart=False):
    global pipe, head
    xs, cs = make_windows(Xsrc)
    torch.manual_seed(SEED); np.random.seed(SEED)
    lat = []; scores = []; rss0 = rss_mb(); anomalies = []
    t_start = time.time()
    restarted = False
    for i in range(N_STREAM):
        if restart and i == RESTART_AT:
            rng = torch.get_rng_state()
            del pipe, head
            globals()["pipe"], globals()["head"], _ = load_model()
            torch.set_rng_state(rng)
            restarted = True
        t0 = time.perf_counter()
        s = score_window(globals()["pipe"], globals()["head"], xs[i], cs[i])
        dt = (time.perf_counter() - t0) * 1000
        if not np.isfinite(s): anomalies.append({"window": i, "score": s})
        scores.append(s)
        if i >= WARMUP: lat.append(dt)
    wall = time.time() - t_start
    lat = np.array(lat)
    rec = {"run": run_name, "device": "cpu", "threads": 4, "n_stream": N_STREAM, "warmup": WARMUP,
           "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
           "latency_ms_mean": float(lat.mean()),
           "throughput_windows_per_s": (N_STREAM - WARMUP) / (lat.sum() / 1000),
           "wall_s": wall, "rss_start_mb": rss0, "rss_end_mb": rss_mb(),
           "rss_peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           "lat_first100_mean_ms": float(lat[:100].mean()), "lat_last100_mean_ms": float(lat[-100:].mean()),
           "anomalies": anomalies, "restarted": restarted,
           "load_info": load_info, "vram": "N/A(CPU)"}
    return np.array(scores), rec

# ---- 主流 + 断点恢复 ----
scores_main, rec_main = stream("main", X, restart=False)
scores_restart, rec_restart = stream("restart", X, restart=True)
restart_identical = bool(np.array_equal(scores_main[RESTART_AT:], scores_restart[RESTART_AT:]))
rec_main["restart_scores_identical_after_400"] = restart_identical

# ---- 离线对照 ----
off = np.load(f"/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/raw_scores/p1a_full_s{SEED}.npz")
off_u = off["scores"][off["units"] == UNIT][:N_STREAM]
diff = scores_main - off_u
cross_agree = float(((scores_main > thr_global) == (off_u > thr_global)).mean())
offline_cmp = {"corr": float(np.corrcoef(scores_main, off_u)[0, 1]),
               "mean_abs_diff": float(np.abs(diff).mean()), "max_abs_diff": float(np.abs(diff).max()),
               "threshold_cross_agreement": cross_agree,
               "rng_note": "离线=训练后RNG状态单次重参数采样(batch32)；流=重新播种seed42单次采样(batch1)；RNG消耗顺序不同，差异为采样噪声；inference_samples均=1，未以后验均值替代"}

# ---- 受控漂移 ----
Xdrift = X.copy()
start_row = int(wt[500]) + 1
Xdrift[start_row:, 0] += 3.0 * float(sx[0])
scores_drift, rec_drift = stream("drift", Xdrift, restart=False)
DRIFT["start_row_value"] = start_row
DRIFT["magnitude_value"] = 3.0 * float(sx[0])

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
drift_report = {
    "protocol": DRIFT,
    "control_fa_total": len(ev_ctrl), "drift_fa_total": len(ev_drift),
    "control_fa_pre_injection_windows300_500": sum(1 for a, c, e in ev_ctrl if e <= 501),
    "drift_fa_pre_injection_windows300_500": sum(1 for a, c, e in ev_drift if e <= 501),
    "control_fa_post_injection_windows501_800": sum(1 for a, c, e in ev_ctrl if a >= 501),
    "drift_fa_post_injection_windows501_800": sum(1 for a, c, e in ev_drift if a >= 501),
    "drift_first_fa_confirm_window": (ev_drift[0][1] if ev_drift else None),
    "note": "u11前800窗全健康（onset≈3554窗），所有事件均为误报；漂移注入后FA增量=漂移致误报",
}
np.savez(f"{OUT}/stream_scores.npz", main=scores_main, restart=scores_restart, drift=scores_drift,
         offline=off_u, wt=wt, thr_global=thr_global)
json.dump({"benchmark_main": rec_main, "benchmark_restart": rec_restart,
           "offline_comparison": offline_cmp, "drift": drift_report,
           "device_note": "CPU基准（t16占用全部GPU）；GPU基准脚本p1c_online_benchmark_gpu.py交runner在GPU间隙执行，协议相同"},
          open(f"{OUT}/online_benchmark_cpu.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({"main": {k: rec_main[k] for k in ["latency_ms_median", "latency_ms_p95", "throughput_windows_per_s", "rss_peak_mb", "lat_first100_mean_ms", "lat_last100_mean_ms", "restart_scores_identical_after_400"]},
                  "offline": offline_cmp, "drift": {k: drift_report[k] for k in ["control_fa_total", "drift_fa_total", "drift_fa_post_injection_windows501_800", "control_fa_post_injection_windows501_800"]}},
                 ensure_ascii=False, indent=1))
print("DONE")